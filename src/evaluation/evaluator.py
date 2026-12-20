""" This module is responsible for evaluating rendering, trajectory and reconstruction metrics"""
import traceback
from argparse import ArgumentParser
from copy import deepcopy
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
import torchvision
from pytorch_msssim import ms_ssim
from scipy.ndimage import median_filter
from torch.utils.data import DataLoader
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision.utils import save_image
from tqdm import tqdm

from src.entities.arguments import OptimizationParams
from src.entities.datasets import get_dataset
from src.entities.gaussian_model import GaussianModel
from src.evaluation.evaluate_merged_map import (RenderFrames, merge_submaps,
                                                refine_global_map)
from src.evaluation.evaluate_reconstruction import evaluate_reconstruction, clean_mesh
from src.evaluation.evaluate_trajectory import evaluate_trajectory
from src.utils.io_utils import load_config, save_dict_to_json
from src.utils.mapper_utils import calc_psnr
from src.utils.utils import (get_render_settings, np2torch,
                             render_gaussian_model, setup_seed, torch2np,
                             calculate_normalmap_from_depthmap)
import os
import random
#from src.utils.refine_utils import get_render_settings_3d,render_gaussian_model_3d
import cv2
from src.utils.mesh_utils import GaussianExtractor, post_process_mesh

def filter_depth_outliers(depth_map, kernel_size=3, threshold=1.0):
    median_filtered = median_filter(depth_map, size=kernel_size)
    abs_diff = np.abs(depth_map - median_filtered)
    outlier_mask = abs_diff > threshold
    depth_map_filtered = np.where(outlier_mask, median_filtered, depth_map)
    return depth_map_filtered

class Evaluator(object):

    def __init__(self, checkpoint_path, config_path, config=None, save_render=True) -> None:
        if config is None:
            self.config = load_config(config_path)
        else:
            self.config = config
        setup_seed(self.config["seed"])

        self.checkpoint_path = Path(checkpoint_path)
        self.device = "cuda"
        self.dataset = get_dataset(self.config["dataset_name"])({**self.config["data"], **self.config["cam"]})
        self.scene_name = self.config["data"]["scene_name"]
        self.dataset_name = self.config["dataset_name"]
        self.use_droid_depth = bool(self.config.get("mapping", {}).get("use_droid_depth", False))
        self.gt_poses = np.array(self.dataset.poses)
        self.fx, self.fy = self.dataset.intrinsics[0, 0], self.dataset.intrinsics[1, 1]
        self.cx, self.cy = self.dataset.intrinsics[0,
                                                   2], self.dataset.intrinsics[1, 2]
        self.width, self.height = self.dataset.width, self.dataset.height

        # Crop `mapping_crop` pixels from every side, matching Mapper.map(). The submap was
        # built on cropped color/depth with the optical center shifted by -crop, so the
        # evaluation must load the same cropped images and use the same shifted intrinsics.
        self.mapping_crop = self.config.get("mapping_crop", 10)
        crop = self.mapping_crop
        self.mapping_intrinsics = self.dataset.intrinsics.copy()
        if crop > 0:
            self.cx -= crop
            self.cy -= crop
            self.width -= 2 * crop
            self.height -= 2 * crop
            self.mapping_intrinsics[0, 2] -= crop
            self.mapping_intrinsics[1, 2] -= crop
        self.save_render = save_render
        if self.save_render:
            self.render_path = self.checkpoint_path / "rendered_imgs"
            self.render_path.mkdir(exist_ok=True, parents=True)

        self.submaps_paths = sorted(list((self.checkpoint_path / "submaps").glob('*')))

        save_dir = Path(self.config["data"]["output_path"])

        offline_video = dict(np.load(f"{save_dir}/video.npz"))
        self.video_traj = offline_video['poses']              # (n_kf, 4, 4) c2w
        self.video_timestamps = offline_video['timestamps']   # (n_kf,) frame ids
        self.droid_disps = offline_video.get("droid_disps")
        self.droid_images = offline_video.get("droid_images")
        self.droid_intrinsics = offline_video.get("droid_intrinsics")
        self.droid_index_by_frame = {
            int(ts): i for i, ts in enumerate(self.video_timestamps)
        }
        self.mapping_width, self.mapping_height = self.width, self.height
        if self.use_droid_depth and self.droid_disps is not None and self.droid_images is not None:
            self.mapping_height = int(self.droid_images.shape[-2])
            self.mapping_width = int(self.droid_images.shape[-1])
            if self.droid_intrinsics is not None:
                fx, fy, cx, cy = self.droid_intrinsics[0]
                self.mapping_intrinsics = np.array(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )

        # frame_id -> c2w lookup, plus per-keyframe estimated/GT trajectories for eval
        self.video_pose_by_frame = {}
        est_poses, gt_poses = [], []
        for i in range(len(self.video_timestamps)):
            ts = int(self.video_timestamps[i])
            self.video_pose_by_frame[ts] = self.video_traj[i]
            est_poses.append(self.video_traj[i])
            gt_poses.append(self.gt_poses[ts])
        self.video_est_poses = np.stack(est_poses)   # (n_kf, 4, 4)
        self.video_gt_poses = np.stack(gt_poses)     # (n_kf, 4, 4)

    def _get_mapping_rgb_depth(self, frame_id):
        """Return aligned DROID RGB/depth when present, sensor RGB-D otherwise."""
        droid_idx = self.droid_index_by_frame.get(int(frame_id))
        if (self.use_droid_depth and droid_idx is not None and self.droid_images is not None
                and self.droid_disps is not None):
            color = self.droid_images[droid_idx]
            if color.ndim == 3 and color.shape[0] == 3:
                color = np.moveaxis(color, 0, -1)
            disp = torch.as_tensor(self.droid_disps[droid_idx], dtype=torch.float32,
                                   device=self.device)[None, None]
            disp = torch.nn.functional.interpolate(
                disp, size=(self.mapping_height, self.mapping_width),
                mode="bilinear", align_corners=False)[0, 0]
            depth = torch.where(
                disp > 1e-6, disp.clamp_min(1e-6).reciprocal(),
                torch.zeros_like(disp),
            ).cpu().numpy()
            return color, depth
        _, color, depth, _ = self.dataset[int(frame_id)]
        return self._crop_gt(color, depth)

    def _crop_gt(self, gt_color, gt_depth):
        """ Crop ``mapping_crop`` pixels from every side of the GT color/depth so they
        match the images the submap was actually built on (see ``Mapper.map``). """
        crop = self.mapping_crop
        if crop > 0:
            gt_color = gt_color[crop:-crop, crop:-crop]
            gt_depth = gt_depth[crop:-crop, crop:-crop]
        return gt_color, gt_depth

    def _get_pose_by_frame(self, keyframe_id, submap=None):
        """ Returns the c2w pose for a keyframe, preferring the final (post-BA)
        video pose. If the DROID frontend dropped the keyframe from the depth
        video, falls back to the pose snapshot stored in the submap checkpoint.
        """
        if keyframe_id in self.video_pose_by_frame:
            return self.video_pose_by_frame[keyframe_id]
        if submap is not None and keyframe_id in submap.get("keyframe_poses", {}):
            return torch2np(submap["keyframe_poses"][keyframe_id])
        raise KeyError(
            f"Frame {keyframe_id} not found in video poses nor in submap keyframe_poses")

    def run_trajectory_eval(self):
        """ Evaluates the estimated trajectory """
        print("Running trajectory evaluation...")
        evaluate_trajectory(self.video_est_poses, self.video_gt_poses, self.checkpoint_path)

    def run_rendering_eval(self):
        """ Renderes the submaps and evaluates the PSNR, LPIPS, SSIM and depth L1 metrics."""
        print("Running rendering evaluation...")
        psnr, lpips, ssim, depth_l1 = [], [], [], []
        color_transform = torchvision.transforms.ToTensor()
        lpips_model = LearnedPerceptualImagePatchSimilarity(
            net_type='alex', normalize=True).to(self.device)
        opt_settings = OptimizationParams(ArgumentParser(
            description="Training script parameters"))

        submaps_paths = sorted(
            list((self.checkpoint_path / "submaps").glob('*.ckpt')))
        for submap_path in tqdm(submaps_paths):
            submap = torch.load(submap_path, map_location=self.device)
            gaussian_model = GaussianModel()
            gaussian_model.training_setup(opt_settings)
            gaussian_model.restore_from_params(
                submap["gaussian_params"], opt_settings)

            for keyframe_id in submap["submap_keyframes"]:

                gt_color, gt_depth = self._get_mapping_rgb_depth(keyframe_id)
                gt_color = color_transform(gt_color).to(self.device)
                gt_depth = np2torch(gt_depth).to(self.device)

                estimate_c2w = self._get_pose_by_frame(keyframe_id, submap)
                estimate_w2c = np.linalg.inv(estimate_c2w)
                render_dict = render_gaussian_model(
                    gaussian_model, get_render_settings(
                        self.mapping_width, self.mapping_height,
                        self.mapping_intrinsics, estimate_w2c))
                rendered_color, rendered_depth = render_dict["color"].detach(
                ), render_dict["depth"][0].detach()
                rendered_color = torch.clamp(rendered_color, min=0.0, max=1.0)
                if self.save_render:
                    torchvision.utils.save_image(
                        rendered_color, self.render_path / f"{keyframe_id:05d}.png")

                mse_loss = torch.nn.functional.mse_loss(
                    rendered_color, gt_color)
                psnr_value = (-10. * torch.log10(mse_loss)).item()
                lpips_value = lpips_model(
                    rendered_color[None], gt_color[None]).item()
                ssim_value = ms_ssim(
                    rendered_color[None], gt_color[None], data_range=1.0, size_average=True).item()
                depth_l1_value = torch.abs(
                    (rendered_depth - gt_depth)).mean().item()

                psnr.append(psnr_value)
                lpips.append(lpips_value)
                ssim.append(ssim_value)
                depth_l1.append(depth_l1_value)

        num_frames = len(psnr)
        metrics = {
            "psnr": sum(psnr) / num_frames,
            "lpips": sum(lpips) / num_frames,
            "ssim": sum(ssim) / num_frames,
            "depth_l1_train_view": sum(depth_l1) / num_frames,
            "num_renders": num_frames
        }
        save_dict_to_json(metrics, "rendering_metrics.json",
                          directory=self.checkpoint_path)

        x = list(range(len(psnr)))
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].plot(x, psnr, label="PSNR")
        axs[0].legend()
        axs[0].set_title("PSNR")
        axs[1].plot(x, ssim, label="SSIM")
        axs[1].legend()
        axs[1].set_title("SSIM")
        axs[2].plot(x, depth_l1, label="Depth L1 (Train view)")
        axs[2].legend()
        axs[2].set_title("Depth L1 Render")
        plt.tight_layout()
        plt.savefig(str(self.checkpoint_path /
                    "rendering_metrics.png"), dpi=300)
        print(metrics)

    def run_reconstruction_eval(self):
        """ Reconstructs the mesh, evaluates it, render novel view depth maps from it, and evaluates them as well """
        print("Running reconstruction evaluation...")

        (self.checkpoint_path / "mesh").mkdir(exist_ok=True, parents=True)
        opt_settings = OptimizationParams(ArgumentParser(
            description="Training script parameters"))
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.mapping_width, self.mapping_height,
            float(self.mapping_intrinsics[0, 0]),
            float(self.mapping_intrinsics[1, 1]),
            float(self.mapping_intrinsics[0, 2]),
            float(self.mapping_intrinsics[1, 2]))
        scale = 1
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=5.0 * scale / 512.0,
            sdf_trunc=0.04 * scale,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

        submaps_paths = sorted(list((self.checkpoint_path / "submaps").glob('*.ckpt')))
        for submap_path in tqdm(submaps_paths):
            submap = torch.load(submap_path, map_location=self.device)
            gaussian_model = GaussianModel()
            gaussian_model.training_setup(opt_settings)
            gaussian_model.restore_from_params(
                submap["gaussian_params"], opt_settings)

            for keyframe_id in submap["submap_keyframes"]:
                estimate_c2w = self._get_pose_by_frame(keyframe_id, submap)
                estimate_w2c = np.linalg.inv(estimate_c2w)
                render_dict = render_gaussian_model(
                    gaussian_model, get_render_settings(
                        self.mapping_width, self.mapping_height,
                        self.mapping_intrinsics, estimate_w2c))
                rendered_color, rendered_depth = render_dict["color"].detach(
                ), render_dict["depth"][0].detach()
                rendered_color = torch.clamp(rendered_color, min=0.0, max=1.0)


                rendered_color = (
                    torch2np(rendered_color.permute(1, 2, 0)) * 255).astype(np.uint8)
                rendered_depth = torch2np(rendered_depth)

                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(rendered_color)),
                    o3d.geometry.Image(rendered_depth),
                    depth_scale=scale,
                    depth_trunc=30,
                    convert_rgb_to_intensity=False)
                volume.integrate(rgbd, intrinsic, estimate_w2c)

        o3d_mesh = volume.extract_triangle_mesh()
        compensate_vector = (-0.0 * scale / 512.0, 2.5 *
                             scale / 512.0, -2.5 * scale / 512.0)
        o3d_mesh = o3d_mesh.translate(compensate_vector)
        o3d_mesh = clean_mesh(o3d_mesh)
        file_name = self.checkpoint_path / "mesh" / "test_mesh.ply"
        o3d.io.write_triangle_mesh(str(file_name), o3d_mesh)
        print(f"Reconstructed mesh saved to {file_name}")


    def run_global_map_eval(self):
        """ Merges the map, evaluates it over training and novel views """
        print("Running global map evaluation...")

        training_frames = RenderFrames(
            self.video_traj, self.video_timestamps, self.dataset,
            self.video_est_poses, self.mapping_height, self.mapping_width,
            self.fx, self.fy, intrinsics=self.mapping_intrinsics,
            crop=self.mapping_crop,
            droid_disps=self.droid_disps if self.use_droid_depth else None,
            droid_images=self.droid_images if self.use_droid_depth else None)
        training_frames = DataLoader(training_frames, batch_size=1, shuffle=True)
        len_frames = len(training_frames)
        training_frames = cycle(training_frames)
        merged_cloud = None

        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.mapping_width, self.mapping_height,
            float(self.mapping_intrinsics[0, 0]),
            float(self.mapping_intrinsics[1, 1]),
            float(self.mapping_intrinsics[0, 2]),
            float(self.mapping_intrinsics[1, 2]))
        refine_iters = int(self.config.get("global_refine_iters", 26000))
        print(f"Global Gaussian refinement iterations: {refine_iters}")
        refined_merged_gaussian_model = refine_global_map(merged_cloud, self.submaps_paths, training_frames, refine_iters, self.checkpoint_path, len_frames=len_frames,
                                                          o3d_intrinsic=intrinsic,
                                                          init_mode=self.config.get("global_init_mode", "hybrid"),
                                                          mesh_binding_voxel_size=self.config.get("mesh_binding_voxel_size", 0.04),
                                                          mesh_binding_exclusion_radius=self.config.get("mesh_binding_exclusion_radius", 0.015),
                                                          densify_until_iter=self.config.get("global_densify_until_iter"),
                                                          densify_max_ratio=self.config.get("global_densify_max_ratio", 1.15),
                                                          enable_densify=self.config.get("global_densify", False))
        ply_path = self.checkpoint_path / f"{self.config['data']['scene_name']}_global_map.ply"
        refined_merged_gaussian_model.save_ply(ply_path)
        print(f"Refined global map saved to {ply_path}")

        if self.config["dataset_name"] != "scannetpp":
            return  # "NVS evaluation only supported for scannetpp"

        eval_config = deepcopy(self.config)
        print(f"?Eval NVS for scene {self.config['data']['scene_name']}...")
        (self.checkpoint_path / "nvs_eval").mkdir(exist_ok=True, parents=True)
        eval_config["data"]["use_train_split"] = False
        test_set = get_dataset(eval_config["dataset_name"])({**eval_config["data"], **eval_config["cam"]})
        test_poses = torch.stack([torch.from_numpy(test_set[i][3]) for i in range(len(test_set))], dim=0)
        test_frames = RenderFrames(test_set, test_poses, self.height, self.width, self.fx, self.fy)

        psnr_list = []
        for i in tqdm(range(len(test_set))):
            gt_color, _, render_settings = (
                test_frames[i]["color"],
                test_frames[i]["depth"],
                test_frames[i]["render_settings"])
            render_dict = render_gaussian_model(refined_merged_gaussian_model, render_settings)
            rendered_color, _ = (render_dict["color"].permute(1, 2, 0), render_dict["depth"],)
            rendered_color = torch.clip(rendered_color, 0, 1)
            save_image(rendered_color.permute(2, 0, 1), self.checkpoint_path / f"nvs_eval/{i:04d}.jpg")
            psnr = calc_psnr(gt_color, rendered_color).mean()
            psnr_list.append(psnr.item())
        print(f"PSNR List: {psnr_list}")
        print(f"Avg. NVS PSNR: {np.array(psnr_list).mean()}")

    def global_map_eval(self):
        print("Running global map evaluation...")
        random.seed()  
        torch.manual_seed(torch.randint(0, 10000, (1,)).item()) 
        save_dir = self.checkpoint_path / "nvs_eval"
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        save_dir = self.checkpoint_path / "nvs_depth"
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        ply_path = self.checkpoint_path / "{}_global_map.ply".format(self.config['data']['scene_name'])
        #ply_path = self.checkpoint_path / "point_cloud.ply"
        gaussian_model = GaussianModel(sh_degree=0)
        gaussian_model.load_ply(ply_path)
        

        color_transform = torchvision.transforms.ToTensor()
        lpips_model = LearnedPerceptualImagePatchSimilarity(
            net_type='alex', normalize=True).to(self.device)

        eval_config = deepcopy(self.config)
        print("Eval NVS for scene {self.config['data']['scene_name']}...")

        eval_config["data"]["use_train_split"] = False

        test_frames = RenderFrames(
            self.video_traj, self.video_timestamps, self.dataset,
            self.video_est_poses, self.mapping_height, self.mapping_width,
            self.fx, self.fy, intrinsics=self.mapping_intrinsics,
            crop=self.mapping_crop,
            droid_disps=self.droid_disps if self.use_droid_depth else None,
            droid_images=self.droid_images if self.use_droid_depth else None)
        #test_frames = RenderFrames(self.dataset, self.gt_poses, self.height, self.width, self.fx, self.fy)
        test_frames = DataLoader(test_frames, batch_size=1, shuffle=True)
        len_frames = len(test_frames)
        test_frames = cycle(test_frames)

        psnr_list = []
        ssim_list = []
        lpips_list = []
        depth_list = []
        
        for i in tqdm(range(0,len_frames)):
            test_frame = next(test_frames)
            gt_color, gt_depth, render_settings, idx= (
                test_frame["color"].squeeze(0),
                test_frame["depth"].squeeze(0),
                test_frame["render_settings"],
                test_frame["frame_id"]
                )

            fig, axs = plt.subplots(1, 3, figsize=(18, 6))
            render_dict = render_gaussian_model(gaussian_model, render_settings)
                                    
            
            gt_color = gt_color.permute(2, 0, 1)  
            
            #gt_color = torch.clamp(gt_color / 255.0, 0, 1)

            rendered_color = render_dict["color"].detach()
            rendered_color = torch.clamp(rendered_color, min=0.0, max=1.0)
            
            depth = render_dict["depth"].detach()
            #gt_color = color_transform(gt_color).to(self.device)
     
            gt_depth_np = gt_depth.cpu().numpy()
            depth_np = depth.squeeze(0).detach().cpu().numpy()
            
            depth_residual = np.abs(gt_depth_np - depth_np)
            depth_sum = 0.0
            depth_single = depth_residual.mean()
            depth_list.append(depth_single)
            
            depth_residual[gt_depth_np == 0.0] = 0.0
            depth_residual = np.clip(depth_residual, 0.0, 0.07)
            
            frame_idx = idx.item()
            if frame_idx  < 2000:
              print(frame_idx)
              
              axs[0].imshow(gt_depth_np, cmap="jet", vmin=0, vmax=6) 
              axs[0].set_title("Ground Truth Depth", fontsize=14)
              axs[0].axis("off")

              axs[1].imshow(depth_np, cmap="jet", vmin=0, vmax=6)
              axs[1].set_title("Rendered Depth", fontsize=14)
              axs[1].axis("off")

              axs[2].imshow(depth_residual, cmap="plasma")
              axs[2].set_title("Depth Residual", fontsize=14)
              axs[2].axis("off")

              fig.suptitle(f"Depth Comparison - Frame {frame_idx:04d}", y=1.02, fontsize=16)
              fig.tight_layout()

              save_dir = self.checkpoint_path / "nvs_depth"

              save_path = save_dir / f"{frame_idx:04d}_depth_comparison.png"
              plt.savefig(str(save_path), dpi=250, bbox_inches="tight")
              plt.close()
            
            
            mse_loss = torch.nn.functional.mse_loss(
                rendered_color, gt_color)
            psnr_value = (-10. * torch.log10(mse_loss)).item()
            lpips_value = lpips_model(
                rendered_color[None], gt_color[None]).item()
            ssim_value = ms_ssim(
                rendered_color[None], gt_color[None], data_range=1.0, size_average=True).item()

            psnr_list.append(psnr_value)
            ssim_list.append(ssim_value)
            lpips_list.append(lpips_value)
           
            save_image(rendered_color, self.checkpoint_path / f"nvs_eval/{frame_idx:04d}_rendered.jpg")
            save_image(gt_color, self.checkpoint_path / f"nvs_eval/{frame_idx:04d}_gt.jpg")

        
        print(f"Avg. NVS PSNR: {np.array(psnr_list).mean()}")
        print(f"Avg. NVS SSIM: {np.array(ssim_list).mean()}")
        print(f"Avg. NVS LPIPS: {np.array(lpips_list).mean()}")
        print(f"Avg. NVS depth l1: {np.array(depth_list).mean()}")
        
        
    def render_eval(self):
        print("Running rendering evaluation on global map ...")
        ply_path = self.checkpoint_path / "{}_global_map.ply".format(self.config['data']['scene_name'])

        gaussian_model = GaussianModel(sh_degree=0)
        gaussian_model.load_ply(ply_path)

        psnr, lpips, ssim, depth_l1 = [], [], [], []
        color_transform = torchvision.transforms.ToTensor()
        lpips_model = LearnedPerceptualImagePatchSimilarity(
            net_type='alex', normalize=True).to(self.device)

        submaps_paths = sorted(list((self.checkpoint_path / "submaps").glob('*.ckpt')))
        for submap_path in tqdm(submaps_paths):
            submap = torch.load(submap_path, map_location=self.device)

            for keyframe_id in submap["submap_keyframes"]:

                gt_color, gt_depth = self._get_mapping_rgb_depth(keyframe_id)
                gt_color = color_transform(gt_color).to(self.device)
                gt_depth = np2torch(gt_depth).to(self.device)

                estimate_c2w = self._get_pose_by_frame(keyframe_id, submap)
                estimate_w2c = np.linalg.inv(estimate_c2w)
                render_settings = get_render_settings(
                    self.mapping_width, self.mapping_height,
                    self.mapping_intrinsics, estimate_w2c)
                render_dict = render_gaussian_model(gaussian_model, render_settings)
                rendered_color, rendered_depth = render_dict["color"].detach(), render_dict["depth"][0].detach()
                rendered_color = torch.clamp(rendered_color, min=0.0, max=1.0)

                if self.save_render:
                    torchvision.utils.save_image(
                        rendered_color, self.render_path / f"{keyframe_id:05d}.png")

                mse_loss = torch.nn.functional.mse_loss(rendered_color, gt_color)
                psnr_value = (-10. * torch.log10(mse_loss)).item()
                lpips_value = lpips_model(rendered_color[None], gt_color[None]).item()
                ssim_value = ms_ssim(rendered_color[None], gt_color[None], data_range=1.0, size_average=True).item()
                depth_l1_value = torch.abs((rendered_depth - gt_depth)).mean().item()

                psnr.append(psnr_value)
                lpips.append(lpips_value)
                ssim.append(ssim_value)
                depth_l1.append(depth_l1_value)

        num_frames = len(psnr)
        metrics = {
            "psnr": sum(psnr) / num_frames,
            "lpips": sum(lpips) / num_frames,
            "ssim": sum(ssim) / num_frames,
            "depth_l1_train_view": sum(depth_l1) / num_frames,
            "num_renders": num_frames
        }
        save_dict_to_json(metrics, "rendering_metrics_global.json",
                          directory=self.checkpoint_path)

        x = list(range(len(psnr)))
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].plot(x, psnr, label="PSNR")
        axs[0].legend()
        axs[0].set_title("PSNR")
        axs[1].plot(x, ssim, label="SSIM")
        axs[1].legend()
        axs[1].set_title("SSIM")
        axs[2].plot(x, depth_l1, label="Depth L1 (Train view)")
        axs[2].legend()
        axs[2].set_title("Depth L1 Render")
        plt.tight_layout()
        plt.savefig(str(self.checkpoint_path / "rendering_metrics_global.png"), dpi=300)
        print(metrics)

    def render_eval_key(self):
        print("Running rendering evaluation on global map ...")
        ply_path = self.checkpoint_path / "{}_global_map.ply".format(self.config['data']['scene_name'])

        gaussian_model = GaussianModel(sh_degree=0)
        gaussian_model.load_ply(ply_path)

        psnr, lpips, ssim, depth_l1 = [], [], [], []
        color_transform = torchvision.transforms.ToTensor()
        lpips_model = LearnedPerceptualImagePatchSimilarity(
            net_type='alex', normalize=True).to(self.device)

        for i in range(len(self.video_timestamps)):
            keyframe_id = int(self.video_timestamps[i])
   
            gt_color, gt_depth = self._get_mapping_rgb_depth(keyframe_id)
            gt_color = color_transform(gt_color).to(self.device)
            gt_depth = np2torch(gt_depth).to(self.device)

            estimate_c2w = self.video_traj[i]
            estimate_w2c = np.linalg.inv(estimate_c2w)
            render_dict = render_gaussian_model(
                gaussian_model,
                get_render_settings(self.mapping_width, self.mapping_height,
                                    self.mapping_intrinsics, estimate_w2c))
            rendered_color, rendered_depth = render_dict["color"].detach(), render_dict["depth"][0].detach()
            rendered_color = torch.clamp(rendered_color, min=0.0, max=1.0)

            if self.save_render:
                torchvision.utils.save_image(
                    rendered_color, self.render_path / f"{keyframe_id:05d}.png")

            mse_loss = torch.nn.functional.mse_loss(rendered_color, gt_color)
            psnr_value = (-10. * torch.log10(mse_loss)).item()
            lpips_value = lpips_model(rendered_color[None], gt_color[None]).item()
            ssim_value = ms_ssim(rendered_color[None], gt_color[None], data_range=1.0, size_average=True).item()
            depth_l1_value = torch.abs((rendered_depth - gt_depth)).mean().item()

            psnr.append(psnr_value)
            lpips.append(lpips_value)
            ssim.append(ssim_value)
            depth_l1.append(depth_l1_value)

        num_frames = len(psnr)
        metrics = {
            "psnr": sum(psnr) / num_frames,
            "lpips": sum(lpips) / num_frames,
            "ssim": sum(ssim) / num_frames,
            "depth_l1_train_view": sum(depth_l1) / num_frames,
            "num_renders": num_frames
        }
        save_dict_to_json(metrics, "rendering_metrics_global.json",
                          directory=self.checkpoint_path)

        x = list(range(len(psnr)))
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].plot(x, psnr, label="PSNR")
        axs[0].legend()
        axs[0].set_title("PSNR")
        axs[1].plot(x, ssim, label="SSIM")
        axs[1].legend()
        axs[1].set_title("SSIM")
        axs[2].plot(x, depth_l1, label="Depth L1 (Train view)")
        axs[2].legend()
        axs[2].set_title("Depth L1 Render")
        plt.tight_layout()
        plt.savefig(str(self.checkpoint_path / "rendering_metrics_global.png"), dpi=300)
        print(metrics)

    def reconstruction_eval(self):
    
        if self.scene_name == "replica":
            file_name = self.checkpoint_path / "mesh" / "test_mesh.ply"
            #file_name = self.checkpoint_path / "mesh"  / "refined_mesh.ply"

            evaluate_reconstruction(file_name,
                                f"/home/ubuntu/data01/xth/Gaussian-SLAM-main/data/Replica-SLAM/snapshots/Replica/cull_replica_mesh/{self.scene_name}.ply",
                                f"/home/ubuntu/data01/xth/Gaussian-SLAM-main/data/Replica-SLAM/snapshots/Replica/cull_replica_mesh/{self.scene_name}_pc_unseen.npy",
                                self.checkpoint_path)

    def run(self):
        """ Runs the general evaluation flow """

        print("Starting evaluation...")


        try:
            self.run_reconstruction_eval()
        except Exception:
            print("Could not run reconstruction eval")
            traceback.print_exc()

        try:
            self.run_global_map_eval()
        except Exception:
            print("Could not run global map eval")
            traceback.print_exc()

        self.render_eval()

        self.reconstruction_eval()
