"""Lightning wrapper for standalone Predictor training."""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from torch.optim.lr_scheduler import MultiStepLR


class PredictorModel(LightningModule):
    """Lightning model for standalone global planning predictor."""

    def __init__(
            self,
            gpus: int,
            batch_size_per_device: int,
            latent_dim: int,
            optimizer_conf: Dict,
            lr_scheduler_conf: Dict,
            loss_weights: Dict,
            use_image: bool = True,
    ) -> None:
        super().__init__()
        self.use_image = use_image
        self.num_semantic_classes = 19
        self.num_plan_steps = 3
        self.max_scene_tokens = 1024
        self.scene_voxel_points = [16, 12, 16]
        sem_dim = latent_dim // 2
        xyz_dim = latent_dim - sem_dim

        self.scene_xyz_embed = nn.Sequential(
            nn.Linear(3, xyz_dim),
            nn.ReLU(inplace=True),
            nn.Linear(xyz_dim, xyz_dim),
        )

        self.scene_semantic_embed = nn.Embedding(self.num_semantic_classes, sem_dim)
        self.scene_token_embed = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
        )

        self.scene_memory_norm = nn.LayerNorm(latent_dim)
        self.scene_memory_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=4,
                dim_feedforward=latent_dim * 4,
                dropout=0.1,
                batch_first=True,
                activation="gelu",
            ),
            num_layers=2,
        )

        self.autoreg_pos_embed = nn.Parameter(
            torch.randn(1, self.num_plan_steps, latent_dim) * 0.02)
        self.autoreg_input_embed = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=latent_dim,
            nhead=4,
            dim_feedforward=latent_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.autoreg_decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)
        self.autoreg_out_norm = nn.LayerNorm(latent_dim)
        self.autoreg_out_head = nn.Linear(latent_dim, 3)

        self.gpus = gpus
        self.batch_size_per_device = batch_size_per_device
        self.optimizer_conf = optimizer_conf
        self.lr_scheduler_conf = lr_scheduler_conf

        self.loss_goal_seq_weight = float(loss_weights.get("goal_seq", 1.0))
        self.loss_full_traj_weight = float(loss_weights.get("full_traj", 0.05))
        self.loss_env_weight = float(loss_weights.get("env", 0.1))

    def build_pred_traj_150(self, gt_init_pos: torch.Tensor,
                            pred_goal_rel_seq: torch.Tensor,
                            horizon: int = 150) -> torch.Tensor:
        seg_pairs = [(0, 60), (60, 120), (120, 149)]
        traj = torch.zeros(
            (pred_goal_rel_seq.shape[0], horizon, 3),
            device=pred_goal_rel_seq.device,
            dtype=pred_goal_rel_seq.dtype,
        )
        traj[:, 0, :] = gt_init_pos
        for seg_idx, (start_idx, end_idx) in enumerate(seg_pairs):
            seg_goal = pred_goal_rel_seq[:, seg_idx, :]
            seg_len = max(end_idx - start_idx, 1)
            step = seg_goal / float(seg_len)
            for t in range(start_idx + 1, end_idx + 1):
                traj[:, t, :] = traj[:, t - 1, :] + step
        return traj

    def compute_walkability_loss(self, pred_goal_rel_seq: torch.Tensor,
                                 gt_init_pos: torch.Tensor,
                                 batch: Dict) -> torch.Tensor:
        if "scene_tokens" not in batch:
            return torch.tensor(0.0, device=pred_goal_rel_seq.device)
        scene_points = batch["scene_tokens"].to(pred_goal_rel_seq.device)

        pred_init_pos_seq = [gt_init_pos]
        for step_idx in range(pred_goal_rel_seq.shape[1] - 1):
            pred_init_pos_seq.append(
                pred_init_pos_seq[-1] + pred_goal_rel_seq[:, step_idx, :])
        pred_init_pos_seq = torch.stack(pred_init_pos_seq, dim=1)

        seg_end_pos_seq = pred_init_pos_seq + pred_goal_rel_seq
        num_interp = 20
        interp = torch.linspace(
            0.0, 1.0, num_interp, device=pred_goal_rel_seq.device).view(1, 1, num_interp, 1)
        traj_points = pred_init_pos_seq.unsqueeze(2) * (1.0 - interp) + seg_end_pos_seq.unsqueeze(2) * interp
        traj_points = traj_points.reshape(traj_points.shape[0], -1, 3)
        traj_xz = traj_points[..., [0, 2]]

        losses = []
        margin = 0.5
        nearby_pad = 2.0
        max_nearby_points = 1024
        for b in range(scene_points.shape[0]):
            sp = scene_points[b]
            semantic_labels = sp[:, 3].long()
            walkable_mask = ((semantic_labels == 0) | (semantic_labels == 1))
            valid_sp = sp[walkable_mask]
            if len(valid_sp) < 1:
                grid_size = batch["grid_size"][0] if batch["grid_size"].ndim > 1 else batch["grid_size"]
                grid_size = grid_size.to(pred_goal_rel_seq.device)
                x_min, x_max, _, _, z_min, z_max = grid_size.tolist()
                bound_penalty = (
                    torch.relu(x_min - traj_xz[b, :, 0]) +
                    torch.relu(traj_xz[b, :, 0] - x_max) +
                    torch.relu(z_min - traj_xz[b, :, 1]) +
                    torch.relu(traj_xz[b, :, 1] - z_max)
                )
                losses.append(bound_penalty.mean())
                continue
            valid_xz = valid_sp[:, [0, 2]]
            traj_min = torch.min(traj_xz[b], dim=0).values - nearby_pad
            traj_max = torch.max(traj_xz[b], dim=0).values + nearby_pad
            nearby_mask = (
                (valid_xz[:, 0] >= traj_min[0]) &
                (valid_xz[:, 0] <= traj_max[0]) &
                (valid_xz[:, 1] >= traj_min[1]) &
                (valid_xz[:, 1] <= traj_max[1])
            )
            nearby_xz = valid_xz[nearby_mask]
            if nearby_xz.shape[0] == 0:
                min_bounds = valid_xz.min(dim=0)[0]
                max_bounds = valid_xz.max(dim=0)[0]
                penalty_min = torch.relu(min_bounds - traj_xz[b])
                penalty_max = torch.relu(traj_xz[b] - max_bounds)
                losses.append((penalty_min + penalty_max).mean())
                continue
            if nearby_xz.shape[0] > max_nearby_points:
                step = nearby_xz.shape[0] / max_nearby_points
                indices = (torch.arange(max_nearby_points, device=nearby_xz.device).float() * step).long()
                nearby_xz = nearby_xz[indices]
            dist_matrix = torch.cdist(traj_xz[b], nearby_xz, p=2.0)
            min_dist, _ = torch.min(dist_matrix, dim=1)
            losses.append(torch.relu(min_dist - margin).mean())
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=pred_goal_rel_seq.device)

    def compute_goal_seq_loss(self, pred_goal_rel_seq: torch.Tensor,
                              batch: Dict) -> torch.Tensor:
        if "gt_goal_rel_seq" not in batch:
            return torch.tensor(0.0, device=pred_goal_rel_seq.device)

        gt_goal_rel_seq = batch["gt_goal_rel_seq"].to(pred_goal_rel_seq.device)
        gt_goal_rel_seq_mask = batch.get("gt_goal_rel_seq_mask", None)

        if gt_goal_rel_seq_mask is None:
            return F.l1_loss(pred_goal_rel_seq, gt_goal_rel_seq)

        seq_mask = gt_goal_rel_seq_mask.to(pred_goal_rel_seq.device).unsqueeze(-1)
        seq_diff = torch.abs(pred_goal_rel_seq - gt_goal_rel_seq)
        denom = torch.clamp(seq_mask.sum() * pred_goal_rel_seq.shape[-1], min=1.0)
        return (seq_diff * seq_mask).sum() / denom

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        if "scene_tokens" not in batch:
            raise RuntimeError("scene_tokens is required for predictor")
        scene_points = batch["scene_tokens"].to(self.autoreg_pos_embed.device)
        if "gt_init_pos" not in batch:
            raise RuntimeError("gt_init_pos is required for predictor")
        gt_init_pos = batch["gt_init_pos"].to(scene_points.device)
        gt_goal_rel_seq = batch.get("gt_goal_rel_seq", None)
        gt_goal_rel_seq_mask = batch.get("gt_goal_rel_seq_mask", None)
        scheduled_sampling_prob = float(batch.get("scheduled_sampling_prob", 0.0))
        if gt_goal_rel_seq is not None:
            gt_goal_rel_seq = gt_goal_rel_seq.to(scene_points.device)
        if gt_goal_rel_seq_mask is not None:
            gt_goal_rel_seq_mask = gt_goal_rel_seq_mask.to(scene_points.device)

        scene_xyz = scene_points[..., :3]
        scene_semantic_idx = scene_points[..., 3].long().clamp(
            min=0, max=self.num_semantic_classes - 1)

        scene_xyz_feat = self.scene_xyz_embed(scene_xyz)
        scene_sem_feat = self.scene_semantic_embed(scene_semantic_idx)
        scene_tokens = self.scene_token_embed(
            torch.cat([scene_xyz_feat, scene_sem_feat], dim=-1))
        scene_memory = self.scene_memory_encoder(
            self.scene_memory_norm(scene_tokens))

        feedback_history_list = [gt_init_pos]
        pred_goal_rel_seq = []

        for step_idx in range(self.num_plan_steps):
            history_pos = torch.stack(feedback_history_list, dim=1)
            decoder_input = self.autoreg_input_embed(history_pos)
            decoder_input = decoder_input + self.autoreg_pos_embed[:, :decoder_input.shape[1], :]

            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                decoder_input.shape[1],
                device=decoder_input.device,
            )

            decoded = self.autoreg_decoder(
                tgt=decoder_input,
                memory=scene_memory,
                tgt_mask=tgt_mask,
            )
            pred_goal_rel = self.autoreg_out_head(
                self.autoreg_out_norm(decoded[:, -1, :]))
            pred_goal_rel_seq.append(pred_goal_rel)

            next_pred_pos = feedback_history_list[-1] + pred_goal_rel
            if step_idx < self.num_plan_steps - 1:
                next_input_pos = next_pred_pos
                if self.training and gt_goal_rel_seq is not None and gt_goal_rel_seq_mask is not None:
                    gt_rel = gt_goal_rel_seq[:, step_idx, :]
                    next_gt_pos = feedback_history_list[-1] + gt_rel
                    use_gt_rand = (
                        torch.rand(gt_goal_rel_seq_mask.shape[0], device=scene_points.device) <
                        scheduled_sampling_prob
                    )
                    use_gt_valid = gt_goal_rel_seq_mask[:, step_idx] > 0.5
                    use_gt = (use_gt_rand & use_gt_valid).unsqueeze(-1)
                    next_input_pos = torch.where(use_gt, next_gt_pos, next_pred_pos)
                feedback_history_list.append(next_input_pos)

        pred_goal_rel_seq = torch.stack(pred_goal_rel_seq, dim=1)

        output = {"pred_goal_rel_seq": pred_goal_rel_seq}
        if "gt_traj_150" in batch:
            gt_traj_150 = batch["gt_traj_150"].to(scene_points.device)
            gt_traj_150_mask = batch.get("gt_traj_150_mask", None)
            if gt_traj_150_mask is not None:
                gt_traj_150_mask = gt_traj_150_mask.to(scene_points.device)
            pred_traj_150 = self.build_pred_traj_150(
                gt_init_pos,
                pred_goal_rel_seq,
                horizon=gt_traj_150.shape[1],
            )
            if gt_traj_150_mask is not None:
                traj_mask = gt_traj_150_mask.unsqueeze(-1)
                traj_diff = torch.abs(pred_traj_150 - gt_traj_150)
                traj_denom = torch.clamp(
                    traj_mask.sum() * traj_diff.shape[-1], min=1.0)
                loss_full_traj = (traj_diff * traj_mask).sum() / traj_denom
            else:
                loss_full_traj = F.l1_loss(pred_traj_150, gt_traj_150)
        else:
            loss_full_traj = torch.tensor(0.0, device=scene_points.device)

        loss_env = self.compute_walkability_loss(pred_goal_rel_seq, gt_init_pos, batch)
        loss_goal_seq = self.compute_goal_seq_loss(pred_goal_rel_seq, batch)
        output["loss_goal_seq"] = loss_goal_seq
        output["loss_full_traj"] = loss_full_traj
        output["loss_env"] = loss_env
        output["gt_init_pos"] = gt_init_pos
        return output

    def training_step(self, batch: Dict) -> torch.Tensor:
        predictor_out = self(batch)
        loss_goal_seq = predictor_out["loss_goal_seq"]
        loss_full_traj = predictor_out["loss_full_traj"]
        loss_env = predictor_out["loss_env"]

        loss = (
            self.loss_goal_seq_weight * loss_goal_seq +
            self.loss_full_traj_weight * loss_full_traj +
            self.loss_env_weight * loss_env
        )

        self.log("train/loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_goal_seq", loss_goal_seq, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_full_traj", loss_full_traj, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        self.log("train/loss_env", loss_env, prog_bar=True, logger=True, on_step=True, on_epoch=False, batch_size=batch["batch_size"])
        return loss

    def validation_step(self, batch: Dict) -> torch.Tensor:
        predictor_out = self(batch)
        loss_goal_seq = predictor_out["loss_goal_seq"]
        loss_full_traj = predictor_out["loss_full_traj"]
        loss_env = predictor_out["loss_env"]

        loss = (
            self.loss_goal_seq_weight * loss_goal_seq +
            self.loss_full_traj_weight * loss_full_traj +
            self.loss_env_weight * loss_env
        )

        self.log("val/loss", loss, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_goal_seq", loss_goal_seq, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_full_traj", loss_full_traj, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        self.log("val/loss_env", loss_env, prog_bar=True, logger=True, on_step=False, on_epoch=True, batch_size=batch["batch_size"])
        return loss

    def configure_optimizers(self):
        lr = self.optimizer_conf["basic_lr_per_img"] * self.batch_size_per_device * self.gpus
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-7)
        scheduler = MultiStepLR(
            optimizer,
            milestones=self.lr_scheduler_conf["milestones"],
            gamma=self.lr_scheduler_conf["gamma"],
        )
        return [[optimizer], [scheduler]]