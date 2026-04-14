"""Lightning wrapper of the pytorch model."""
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from smplx import SMPLLayer
from smplx.lbs import vertices2joints
from torch.optim.lr_scheduler import MultiStepLR

from pedgen.model.diffusion_utils import (MLPHead, MotionTransformer,
                                          cosine_beta_schedule, get_dct_matrix)
#from pedgen.utils.rot import (create_ground_map, positional_encoding_2d, rotation_6d_to_matrix)
from pedgen.utils.rot import positional_encoding_2d, rotation_6d_to_matrix

class PedGenModel(LightningModule):
    """Lightning model for pedestrian generation."""
    def __init__(
            self,
            gpus: int,
            batch_size_per_device: int,
            diffuser_conf: Dict,
            noise_steps: int,
            ddim_timesteps: int,
            optimizer_conf: Dict,
            mod_train: float,
            num_sample: int,
            lr_scheduler_conf: Dict,
            #多模态条件输入
            use_goal: bool = False,
            use_image: bool = False,
            use_beta: bool = False,
        ) -> None:
            super().__init__()#调用pl.LightningModule的构造方法
            self.noise_steps = noise_steps
            self.ddim_timesteps = ddim_timesteps
            self.beta = cosine_beta_schedule(self.noise_steps)#加噪率
            alpha = 1. - self.beta
            alpha_hat = torch.cumprod(alpha, dim=0)
            self.register_buffer("alpha", alpha)
            self.register_buffer("alpha_hat", alpha_hat)
            self.diffuser = MotionTransformer(**diffuser_conf)#将其初始化为MotionTransformer类的一个实例，配置参数是**

            self.criterion = F.mse_loss#重建损失用 MSE
            self.criterion_traj = F.l1_loss#轨迹损失用 L1
            self.criterion_goal = F.l1_loss#起点/目标损失用 L1

            self.optimizer_conf = optimizer_conf
            self.lr_scheduler_conf = lr_scheduler_conf
            self.gpus = gpus
            self.batch_size_per_device = batch_size_per_device
            self.mod_train = mod_train

            self.num_sample = num_sample
            self.use_goal = use_goal
            self.use_beta = use_beta
            self.use_image = use_image

            self.smpl = SMPLLayer(model_path="smpl", gender='neutral')
            for param in self.smpl.parameters():
                param.requires_grad = False

            if self.use_goal:
                self.goal_embed = MLPHead(3, diffuser_conf["latent_dim"])
            if self.use_beta:
                self.beta_embed = MLPHead(10, diffuser_conf["latent_dim"])

            img_ch_in = 40  # hardcoded
            self.img_embed = MLPHead(img_ch_in, diffuser_conf["latent_dim"])
            self.img_cross_attn_norm = nn.LayerNorm(diffuser_conf["latent_dim"])
            self.img_cross_attn = nn.MultiheadAttention(
                diffuser_conf["latent_dim"],
                diffuser_conf["num_heads"],
                dropout=0.2,
                batch_first=True)

            self.cond_embed = nn.Parameter(torch.zeros(diffuser_conf["latent_dim"]))#cond_embed是可学习的参数

            self.mask_embed = nn.Parameter(torch.zeros(diffuser_conf["input_feats"]))

            self.ddim_timestep_seq = np.asarray(
                list(
                    range(0, self.noise_steps,
                        self.noise_steps // self.ddim_timesteps))) + 1
            self.ddim_timestep_predv_seq = np.append(np.array([0]),
                                                    self.ddim_timestep_seq[:-1])

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:  #原始输入图像、时间步、随机噪声
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None]#去噪部分：干净信号的比例
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None]#噪声部分
        return sqrt_alpha_hat * x0 + sqrt_one_minus_alpha_hat * noise #返回xt
    
    #定义模型在训练时如何学习
    def forward(self, batch: Dict) -> Dict:
        B = batch['img'].shape[0]
        full_motion = self.get_full_motion(batch)#得到GT动作
        cond_embed = self.get_condition(batch)#最终给扩散模型的条件

        # classifier free sampling
        if np.random.random() > self.mod_train:
            cond_embed = None

        # randomly sample timesteps
        ts = torch.randint(0, self.noise_steps, ((B + 1) // 2,))
        if B % 2 == 1:
            ts = torch.cat([ts, self.noise_steps - ts[:-1] - 1], dim=0).long()
        else:
            ts = torch.cat([ts, self.noise_steps - ts - 1], dim=0).long()
        ts = ts.to(self.device)

        # generate Gaussian noise
        noise = torch.randn_like(full_motion)

        # calculate x_t, forward diffusion process
        x_t = self.q_sample(x0=full_motion, t=ts, noise=noise)

        #如果某些时间步被mask，就用特殊可学习向量替换
        if "motion_mask" in batch:
            x_t[batch["motion_mask"] == 1] = self.mask_embed

        # predict noise
        pred_motion = self.diffuser(x_t, ts, cond_embed=cond_embed)#扩散模型预测

        # calculate loss
        if "motion_mask" in batch:
            pred_motion[batch["motion_mask"] == 1] = 0
            full_motion[batch["motion_mask"] == 1] = 0

        loss = self.criterion(pred_motion, full_motion)

        loss_dict = {
            'loss': loss,
            'loss_rec': loss.item(),
        }

        local_trans = pred_motion[..., :3]
        gt_local_trans = full_motion[..., :3]

        local_trans_sum = torch.cumsum(local_trans, dim=-2)
        gt_local_trans_sum = torch.cumsum(gt_local_trans, dim=-2)
        #轨迹损失
        loss_traj = self.criterion_traj(local_trans_sum, gt_local_trans_sum) * 1.0
        loss_dict["loss_traj"] = loss_traj
        loss_dict["loss"] += loss_traj

        #把预测动作和 GT 动作都喂进 SMPL，得到两边对应的人体关节位置，然后比较关节位置
        betas = batch["betas"].unsqueeze(1).repeat(1, 60, 1).reshape(-1, 10)
        pred_smpl_output = self.smpl(
            transl=None,
            betas=betas,
            global_orient=None,
            body_pose=rotation_6d_to_matrix(pred_motion[..., 9:].reshape(-1, 23, 6)),
        )

        pred_joint_locations = vertices2joints(self.smpl.J_regressor, pred_smpl_output.vertices)

        gt_smpl_output = self.smpl(
            transl=None,
            betas=betas,
            global_orient=None,
            body_pose=rotation_6d_to_matrix(full_motion[..., 9:].reshape(-1, 23, 6)),
        )

        gt_joint_locations = vertices2joints(self.smpl.J_regressor, gt_smpl_output.vertices)
        loss_geo = self.criterion(pred_joint_locations, gt_joint_locations)#几何损失

        loss_dict["loss_geo"] = loss_geo.item()
        loss_dict["loss"] += loss_geo
        return loss_dict

    #Lightning的训练入口
    def training_step(self, batch: Dict) -> Dict:
        loss_dict = self(batch)#调用forward，得到loss，把其中标量项写入日志
        for key, val in loss_dict.items():
            # 过滤掉多维张量，只允许标量写入日志
            if isinstance(val, torch.Tensor) and val.numel() > 1:
                continue
            
            self.log("train/" + key,
                     val,
                     prog_bar=True,
                     logger=True,
                     on_step=True,
                     on_epoch=False,
                     batch_size=batch["batch_size"])
        return loss_dict
    
    #把各种条件融合成 cond_embed
    def get_condition(self, batch):
        B = batch['img'].shape[0]#取 batch size
        cond_embed = self.cond_embed.unsqueeze(0).repeat(B, 1)
        goal_rel = batch.get("gt_goal_rel", None)
        if self.use_goal and goal_rel is None:
            raise RuntimeError("gt_goal_rel is required when use_goal=True")
        if goal_rel is not None:
            goal_rel = goal_rel.to(self.device)

        if self.use_goal:
            cond_embed = cond_embed + self.goal_embed(goal_rel)
        if self.use_beta:
            cond_embed = cond_embed + self.beta_embed(batch["betas"])

        if "new_img" not in batch:
            raise RuntimeError("new_img is required for diffuser condition")
        img = batch["new_img"]
        img_feature = img[..., :-2]
        img_pos = img[..., -2:]
        img_pos_embed = positional_encoding_2d(img_pos, self.diffuser.latent_dim)
        img_embed = self.img_embed(img_feature) + img_pos_embed
        cond_embed = cond_embed.unsqueeze(1)
        #学习条件cond_embed与场景img_embed的关系
        cond_embed_res = self.img_cross_attn(
            query=cond_embed,
            key=self.img_cross_attn_norm(img_embed),
            value=self.img_cross_attn_norm(img_embed))
        cond_embed = (cond_embed + cond_embed_res[0]).squeeze(1)

        return cond_embed
    #把人体的位移、朝向、肢体动作打包成一个大向量
    def get_full_motion(self, batch):
        local_trans = batch["global_trans"].clone()
        local_trans[:, 0, :] = 0
        local_trans[:, 1:, :] -= batch["global_trans"][:, :-1, :]
        local_orient = batch["global_orient"]
        full_motion = torch.cat([local_trans, local_orient, batch["body_pose"]],dim=-1)
        return full_motion

    #扩散采样阶段
    def sample_ddim_progressive(self,
                            batch_size,
                            cond_embed,
                            target_goal_rel=None,
                            hand_shake=False):
        seq_len = self.diffuser.num_frames
        feat_dim = self.diffuser.input_feats
        x = torch.randn(batch_size, seq_len, feat_dim, device=self.device)

        with torch.no_grad():
            for i in reversed(range(0, self.ddim_timesteps)):
                t = (torch.ones(batch_size, device=self.device) *
                    self.ddim_timestep_seq[i]).long()
                predv_t = (torch.ones(batch_size, device=self.device) *
                        self.ddim_timestep_predv_seq[i]).long()

                alpha_hat = self.alpha_hat[t][:, None, None]
                alpha_hat_predv = self.alpha_hat[predv_t][:, None, None]

                predicted_x0 = self.diffuser(x, t, cond_embed=cond_embed)
                predicted_x0 = self.inpaint_cond(
                    predicted_x0,
                    target_goal_rel=target_goal_rel,
                )

                if hand_shake:
                    predicted_x0 = self.hand_shake(predicted_x0)

                predicted_noise = (
                    x - torch.sqrt(alpha_hat) * predicted_x0
                ) / torch.sqrt(1 - alpha_hat)

                if i > 0:
                    pred_dir_xt = torch.sqrt(1 - alpha_hat_predv) * predicted_noise
                    x_predv = torch.sqrt(alpha_hat_predv) * predicted_x0 + pred_dir_xt
                else:
                    x_predv = predicted_x0

                x = x_predv

        return x

    def sample_ddim_progressive_partial(self, xt, x0):
        """
        Generate samples from the model and yield samples from each timestep.

        Args are the same as sample_ddim()
        Returns a generator contains x_{predv_t}, shape as [sample_num, n_pred, 3 * joints_num]
        """
        sample_num = xt.shape[0]
        x = xt

        with torch.no_grad():
            for i in reversed(range(0, 70)):  # hardcoded as add noise t=100
                t = (torch.ones(sample_num) *
                     self.ddim_timestep_seq[i]).long().to(self.device)
                predv_t = (torch.ones(sample_num) *
                          self.ddim_timestep_predv_seq[i]).long().to(self.device)

                alpha_hat = self.alpha_hat[t][:, None, None]  # type: ignore
                alpha_hat_predv = self.alpha_hat[predv_t][  # type: ignore
                    :, None, None]

                predicted_x0 = self.diffuser(x, t, cond_embed=None)
                predicted_x0 = self.inpaint_soft(predicted_x0, x0)

                predicted_noise = (x - torch.sqrt(
                    (alpha_hat)) * predicted_x0) / torch.sqrt(1 - alpha_hat)

                if i > 0:
                    pred_dir_xt = torch.sqrt(1 -
                                             alpha_hat_predv) * predicted_noise
                    x_predv = torch.sqrt(
                        alpha_hat_predv) * predicted_x0 + pred_dir_xt
                else:
                    x_predv = predicted_x0

                x = x_predv

            return x

    #用于长序列拼接时，对中间某一段施加软 mask，让生成结果和已有片段平滑混合。
    def inpaint_soft(self, predicted_x0, x0):
        mask = torch.ones([60]).cuda().float()
        mask[10:20] = torch.linspace(0.80, 0.1, 10).cuda()
        mask[20:30] = 0.1
        mask[30:40] = torch.linspace(0.1, 0.8, 10).cuda()
        mask = mask.unsqueeze(0).unsqueeze(-1).repeat(x0.shape[0], 1, x0.shape[2])
        predicted_x0 = predicted_x0 * (1. - mask) + x0 * mask

        return predicted_x0

    # 确保生成轨迹别偏离目标太多
    def inpaint_cond(self, x0, target_goal_rel=None):#target_goal=预测出的pred_goal_rel
        x0[:, 0, :3] = 0.0 # 强制首帧相对位移为0
        if self.use_goal and target_goal_rel is not None:
            pred_rel = torch.sum(x0[:, :, :3], dim=1) # 扩散模型当前生成的相对位移
            rel_residual = (target_goal_rel - pred_rel).unsqueeze(1)
            x0[:, 1:, :3] = x0[:, 1:, :3] + rel_residual / (x0.shape[1] - 1)#残差均摊，但不分配给首帧，保证首帧相对位移为0
            x0[:, 0, :3] = 0.0
        return x0

    def hand_shake(self, x0):#对相邻片段前后 10 帧做线性混合
        mask = torch.linspace(1.0, 0.0, 10, device=x0.device)
        mask = mask.unsqueeze(0).unsqueeze(-1).repeat(x0.shape[0] - 1, 1, x0.shape[2])

        x0_predv = x0[:-1, -10:, :].clone()
        x0_next = x0[1:, :10, :].clone()
        x0[:-1, -10:, :] = x0_predv * mask + (1.0 - mask) * x0_next
        x0[1:, :10, :] = x0_predv * mask + (1.0 - mask) * x0_next

        return x0

    def smooth_motion(self, samples):#用 DCT / IDCT 对动作做频域平滑
        dct, idct = get_dct_matrix(samples.shape[2])
        dct = dct.to(samples.device)
        idct = idct.to(samples.device)
        dct_frames = samples.shape[2] // 6
        dct = dct[:dct_frames, :]
        idct = idct[:, :dct_frames]
        samples = idct @ (dct @ samples)
        return samples

    @torch.no_grad()
    def sample(self,
            batch_size,
            cond_embed,
            num_samples=50,
            target_goal_rel=None,
            hand_shake=False) -> torch.Tensor:
        samples = []
        for _ in range(num_samples):
            samples.append(
                self.sample_ddim_progressive(
                    batch_size,
                    cond_embed,
                    target_goal_rel=target_goal_rel,
                    hand_shake=hand_shake,
                )
            )
        samples = torch.stack(samples, dim=1)   # [B, num_samples, T, D]
        return samples

    def eval_step(self, batch: Dict) -> Dict:
        cond_embed = self.get_condition(batch)
        batch_size = batch["img"].shape[0]

        target_goal_rel = batch.get("gt_goal_rel", None)
        if target_goal_rel is not None:
            target_goal_rel = target_goal_rel.to(self.device)

        samples = self.sample(
            batch_size,
            cond_embed,
            self.num_sample,
            target_goal_rel=target_goal_rel,
            hand_shake=False,
        )
        samples = self.smooth_motion(samples)

        out_dict = {}
        local_trans = samples[..., :3]
        out_dict["pred_global_orient"] = samples[..., 3:9]

        init_global_trans = batch["global_trans"][:, 0, :][:, None, None, :]
        pred_global_trans = torch.cumsum(local_trans, dim=-2)
        pred_global_trans = pred_global_trans + init_global_trans

        out_dict["pred_global_trans"] = pred_global_trans
        out_dict["pred_body_pose"] = samples[..., 9:]
        out_dict["pred_init_pos"] = batch["global_trans"][:, 0, :]

        return out_dict
    
    def validation_step(self, batch: Dict) -> Dict:
        return self.eval_step(batch)

    def test_step(self, batch: Dict) -> Dict:
        return self.eval_step(batch)

    # 用于推理demo。扩散模型根据条件直接生成60帧动作。
    def predict_step(self, batch: Dict) -> Dict:
        return self.eval_step(batch)
