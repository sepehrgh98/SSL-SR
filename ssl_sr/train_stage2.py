import os
from argparse import ArgumentParser
import copy

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from accelerate import Accelerator
from accelerate.utils import set_seed
from einops import rearrange
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import pyiqa
from torch.nn import functional as F

from ssl_sr.model import ControlLDM, SwinIR, Diffusion
from ssl_sr.utils.common import instantiate_from_config, to, log_txt_as_img
from ssl_sr.sampler import SpacedSampler
from ssl_sr.dataset.SSLCreator import create_ssl_datasets


from .utils.common import (
    wavelet_reconstruction,
    trace_vram_usage,
    make_tiled_fn,
    VRAMPeakMonitor,
)


from .utils.similarity import (psnr,
                        lpips,
                        niqe,
                        clipiqa
                        )



def grad_energy(x):
    # x: [B,C,H,W], assume [0,1]
    if x.shape[1] == 3:
        y = 0.299*x[:,0:1] + 0.587*x[:,1:2] + 0.114*x[:,2:3]
    else:
        y = x

    gx = y[:,:,:,1:] - y[:,:,:,:-1]
    gy = y[:,:,1:,:] - y[:,:,:-1,:]

    return gx.abs().mean(dim=[1,2,3]) + gy.abs().mean(dim=[1,2,3])

@torch.no_grad()
def ema_update(teacher, student, decay):
    total_dist = 0.0
    n_params = 0

    for p_t, p_s in zip(
        teacher.controlnet.parameters(),
        student.controlnet.parameters()
    ):
        # EMA update
        p_t.data.mul_(decay).add_(p_s.data, alpha=1 - decay)

        # EMA distance (L1)
        total_dist += torch.mean(torch.abs(p_t.data - p_s.data)).item()
        n_params += 1

    ema_distance = total_dist / max(n_params, 1)
    return ema_distance

def to_01(x):
    # x in [-1,1] -> [0,1]
    return (x.clamp(-1, 1) + 1) / 2

@torch.no_grad()
def run_validation(
    *,
    accelerator,
    teacher_cldm,
    swinir,
    sampler,
    diffusion,
    val_loader,
    device,
    lpips_fn,
    psnr_fn,
    steps=50,
    cfg_scale=1.0,
    writer=None,
    global_step=0,
    save_dir=None,
    best_tracker=None,   # dict like {"best_psnr": -1, "best_lpips": 1e9}
    save_metric="psnr",  # "psnr" or "lpips"
    log_images=False,
    max_log_images=8,
):
    teacher_cldm.eval()
    swinir.eval()

    

    all_psnr = []
    all_lpips = []

    # Optionally log a small fixed batch
    first_batch_images = None

    for batch in val_loader:
        to(batch, device)  
        gt, lq, prompt = batch

        gt = rearrange(gt, "b h w c -> b c h w").contiguous().float()
        lq = rearrange(lq, "b h w c -> b c h w").contiguous().float()

        with torch.no_grad():

            clean = swinir(lq)
            cond = teacher_cldm.prepare_condition(clean, prompt)

        bs, _, h0, w0 = lq.shape
        bs, _, h2, w2 = cond["c_img"].shape

        x_0 = cond["c_img"]

        x_T = diffusion.q_sample(
                x_0,
                torch.full(
                    (bs,),
                    diffusion.num_timesteps - 1,
                    dtype=torch.long,
                    device=device,
                ),
                torch.randn(x_0.shape, dtype=torch.float32, device=device),
            )

        z = sampler.sample(
            model=teacher_cldm,
            device=device,
            steps=steps,
            x_size=(bs, 4, h2, w2),
            cond=cond,
            uncond=None,
            cfg_scale=cfg_scale,
            x_T=x_T,
            progress=False,
        )

        pred = teacher_cldm.vae_decode(z)  # [-1,1]



        # Metrics
        pred_01 = to_01(pred)
        gt_01 = to_01(gt)

        psnr_vals = psnr(pred_01, gt_01, psnr_fn)
        lpips_vals = lpips(pred_01, gt_01, lpips_fn)


        all_psnr.append(psnr_vals)
        all_lpips.append(lpips_vals)

        if log_images and first_batch_images is None:
            # store for logging after gather
            first_batch_images = {
                "lq": lq[:max_log_images].detach().cpu(),
                "gt": gt[:max_log_images].detach().cpu(),
                "pred": pred[:max_log_images].detach().cpu(),
                "clean": clean[:max_log_images].detach().cpu(),
            }

    # Concatenate on each process
    all_psnr = torch.cat(all_psnr, dim=0)
    all_lpips = torch.cat(all_lpips, dim=0)

    # Gather across processes
    gathered_psnr = accelerator.gather(all_psnr)
    gathered_lpips = accelerator.gather(all_lpips)

    mean_psnr = gathered_psnr.mean().item()
    mean_lpips = gathered_lpips.mean().item()

    if accelerator.is_main_process and writer is not None:
        writer.add_scalar("val/psnr", mean_psnr, global_step)
        writer.add_scalar("val/lpips", mean_lpips, global_step)

    # Image logging (main process only)
    if accelerator.is_main_process and writer is not None and log_images and first_batch_images is not None:
        from torchvision.utils import make_grid

        pred_vis = to_01(first_batch_images["pred"])
        gt_vis   = to_01(first_batch_images["gt"])

        writer.add_image("val/pred", make_grid(pred_vis, nrow=4), global_step)
        writer.add_image("val/gt",   make_grid(gt_vis, nrow=4), global_step)
        writer.add_image("val/lq",   make_grid(first_batch_images["lq"], nrow=4), global_step)
        writer.add_image("val/clean_condition", make_grid(first_batch_images["clean"], nrow=4), global_step)



    teacher_cldm.train()
    swinir.train()

    return {"psnr": mean_psnr, "lpips": mean_lpips}



def main(args) -> None:
    # Setup accelerator:
    accelerator = Accelerator(split_batches=True)
    set_seed(231, device_specific=True)
    device = accelerator.device
    cfg = OmegaConf.load(args.config)

    # Setup an experiment folder:
    if accelerator.is_main_process:
        exp_dir = cfg.train.exp_dir
        os.makedirs(exp_dir, exist_ok=True)
        ckpt_dir = os.path.join(exp_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"Experiment directory created at {exp_dir}")

    # Create model:
    student_cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)
    sd = torch.load(cfg.train.sd_path, map_location="cpu")["state_dict"]
    unused, missing = student_cldm.load_pretrained_sd(sd)
    if accelerator.is_main_process:
        print(
            f"strictly load pretrained SD weight from {cfg.train.sd_path}\n"
            f"unused weights: {unused}\n"
            f"missing weights: {missing}"
        )

    if cfg.train.resume:
        student_cldm.load_controlnet_from_ckpt(torch.load(cfg.train.resume, map_location="cpu"))
        if accelerator.is_main_process:
            print(
                f"strictly load controlnet weight from checkpoint: {cfg.train.resume}"
            )
    else:
        init_with_new_zero, init_with_scratch = student_cldm.load_controlnet_from_unet()
        if accelerator.is_main_process:
            print(
                f"strictly load controlnet weight from pretrained SD\n"
                f"weights initialized with newly added zeros: {init_with_new_zero}\n"
                f"weights initialized from scratch: {init_with_scratch}"
            )


    teacher_cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)

    # load pre-trained SD weight
    sd = torch.load(cfg.train.sd_path, map_location="cpu")["state_dict"]
    unused, missing = teacher_cldm.load_pretrained_sd(sd)
    if accelerator.is_main_process:
        print(
            f"strictly load pretrained SD weight from {cfg.train.sd_path}\n"
            f"unused weights: {unused}\n"
            f"missing weights: {missing}"
        )

    # load controlnet weight
    if cfg.train.resume:
        teacher_cldm.load_controlnet_from_ckpt(torch.load(cfg.train.resume, map_location="cpu"))
        if accelerator.is_main_process:
            print(
                f"strictly load controlnet weight from checkpoint: {cfg.train.resume}"
            )
    else:
        init_with_new_zero, init_with_scratch = teacher_cldm.load_controlnet_from_unet()
        if accelerator.is_main_process:
            print(
                f"strictly load controlnet weight from pretrained SD\n"
                f"weights initialized with newly added zeros: {init_with_new_zero}\n"
                f"weights initialized from scratch: {init_with_scratch}"
            )


    for p in student_cldm.parameters():
        p.requires_grad = False
    for p in student_cldm.controlnet.parameters():
        p.requires_grad = True

    for p in teacher_cldm.parameters():
        p.requires_grad = False


    swinir: SwinIR = instantiate_from_config(cfg.model.swinir)
    sd = torch.load(cfg.train.swinir_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in sd.items()
    }
    swinir.load_state_dict(sd, strict=True)
    for p in swinir.parameters():
        p.requires_grad = False
    if accelerator.is_main_process:
        print(f"load SwinIR from {cfg.train.swinir_path}")

    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)

    # Setup optimizer:
    opt = torch.optim.AdamW(student_cldm.controlnet.parameters(), lr=cfg.train.learning_rate)



    labeled_ds, unlabeled_ds = create_ssl_datasets(
        dataset_dir=cfg.dataset.dataset_dir,
        ssl_ratio=cfg.dataset.ssl_ratio,
        seed=cfg.dataset.seed,
        **cfg.dataset.codeformer
    )



    B = cfg.train.batch_size
    r = cfg.dataset.ssl_ratio

    num_labeled = int(B * r)
    num_unlabeled = B - num_labeled

    labeled_loader = DataLoader(
        labeled_ds, 
        batch_size=num_labeled, 
        shuffle=True, 
        num_workers=cfg.train.num_workers,
        drop_last=True,
        pin_memory=True,
    )

    unlabeled_loader = DataLoader(
        unlabeled_ds, 
        batch_size=num_unlabeled, 
        shuffle=True, 
        num_workers=cfg.train.num_workers,
        drop_last=True,
        pin_memory=True,
    )
    if accelerator.is_main_process:
        print(f"Dataset contains {len(labeled_ds):,} labeld images and {len(unlabeled_ds):,} unlabeld images")


    # val dataset

    val_labeled_ds, _ = create_ssl_datasets(
        dataset_dir=cfg.val.dataset_dir,
        ssl_ratio=1,
        seed=cfg.dataset.seed,
        **cfg.dataset.codeformer
    )

    val_labeled_loader = DataLoader(
        val_labeled_ds, 
        batch_size=cfg.val.batch_size, 
    )



    # Prepare models for training:
    student_cldm.train().to(device)
    teacher_cldm.eval().to(device)
    swinir.eval().to(device)
    diffusion.to(device)
    teacher_cldm, student_cldm, opt, labeled_loader, unlabeled_loader, val_labeled_loader = accelerator.prepare(teacher_cldm, student_cldm, opt, labeled_loader, unlabeled_loader, val_labeled_loader)
    pure_student_cldm: ControlLDM = accelerator.unwrap_model(student_cldm)
    noise_aug_timestep = cfg.train.noise_aug_timestep

    # Variables for monitoring/logging purposes:
    global_step = 0
    max_steps = cfg.train.train_steps
    step_loss = []
    step_supervised_loss = []
    step_unsupervised_loss = []
    step_ema = []
    step_pgt_q = {
        "psnr": [],
        "lpips": [],
        "clipiqa": []
    }


    epoch = 0
    epoch_loss = []
    epoch_supervised_loss = []
    epoch_unsupervised_loss = []
    q_metrics_model = {
        "psnr": pyiqa.create_metric('psnr'),
        "lpips": pyiqa.create_metric('lpips'),
        "niqe": pyiqa.create_metric('niqe'),
        "clipiqa": pyiqa.create_metric('clipiqa'),
    }
    print("[INFO] Quality metrics defined...")
    sampler = SpacedSampler(
        diffusion.betas, diffusion.parameterization, rescale_cfg=False
    )
    if accelerator.is_main_process:
        writer = SummaryWriter(exp_dir)
        print(f"Training for {max_steps} steps...")

    while global_step < max_steps:
        pbar = tqdm(
            iterable=None,
            disable=not accelerator.is_main_process,
            unit="batch",
            total=len(labeled_loader),
        )
        for s_batch, us_batch in zip(labeled_loader, unlabeled_loader):

            # -------------------------
            # Supervised Path
            # -------------------------

            to(s_batch, device)
            s_gt, s_lq, s_prompt = s_batch

            s_gt = rearrange(s_gt, "b h w c -> b c h w").contiguous().float()
            s_lq = rearrange(s_lq, "b h w c -> b c h w").contiguous().float()

            with torch.no_grad():
                s_z_0 = pure_student_cldm.vae_encode(s_gt)
                s_clean = swinir(s_lq)
                s_cond = pure_student_cldm.prepare_condition(s_clean, s_prompt)
                # noise augmentation
                s_cond_aug = copy.deepcopy(s_cond)
                if noise_aug_timestep > 0:
                    s_cond_aug["c_img"] = diffusion.q_sample(
                        x_start=s_cond_aug["c_img"],
                        t=torch.randint(
                            0, noise_aug_timestep, (s_z_0.shape[0],), device=device
                        ),
                        noise=torch.randn_like(s_cond_aug["c_img"]),
                    )
            t_sup = torch.randint(
                0, diffusion.num_timesteps, (s_z_0.shape[0],), device=device
            )

            supervised_loss = diffusion.p_losses(student_cldm, s_z_0, t_sup, s_cond_aug)

            # -------------------------
            # Unsupervised Path
            # -------------------------
            to(us_batch, device)
            us_gt, us_lq, weak_lq, strong_lq, us_prompt = us_batch

            us_gt = rearrange(us_gt, "b h w c -> b c h w").contiguous().float()
            us_lq = rearrange(us_lq, "b h w c -> b c h w").contiguous().float()
            weak_lq = rearrange(weak_lq, "b h w c -> b c h w").contiguous().float()
            strong_lq = rearrange(strong_lq, "b h w c -> b c h w").contiguous().float()


            # -------------------------
            # Teacher Path (weak -> pseudo GT) + (strong -> agreement only)
            # -------------------------

            with torch.no_grad():
                bs, _, h, w = weak_lq.shape
                
                # ===== Weak teacher prediction =====
                weak_clean = swinir(weak_lq)

                weak_cond = teacher_cldm.prepare_condition(
                    weak_clean,
                    us_prompt,
                )

                h2, w2 = weak_cond["c_img"].shape[2:]

                weak_x_0 = weak_cond["c_img"]
                weak_x_T = diffusion.q_sample(
                    weak_x_0,
                    torch.full(
                        (bs,),
                        diffusion.num_timesteps - 1,
                        dtype=torch.long,
                        device=device,
                    ),
                    torch.randn(weak_x_0.shape, dtype=torch.float32, device=device),
                )

                if noise_aug_timestep > 0:
                    weak_cond["c_img"] = diffusion.q_sample(
                        x_start=weak_cond["c_img"],
                        t=torch.full(size=(bs,), fill_value=noise_aug_timestep, device=device),
                        noise=torch.randn_like(weak_cond["c_img"]),
                    )


                pseudo_gt_z = sampler.sample(
                    model=teacher_cldm,
                    device=device,
                    steps=50,
                    x_size=(bs, 4, h2, w2),
                    cond=weak_cond,
                    uncond=None,
                    cfg_scale=1.0,
                    x_T=weak_x_T,
                    progress=True,
                )

                pseudo_gt = teacher_cldm.vae_decode(
                    pseudo_gt_z
                )


                # # print("==============>", weak_clean.min(), weak_clean.max())
                # E_hat    = grad_energy(pseudo_gt)      # diffusion output
                # E_swinir = grad_energy(weak_clean)   # SwinIR baseline

                # ratio = E_hat / (E_swinir + 1e-6)

                # niqe_scores = niqe(pseudo_gt.clamp(0,1), q_metrics_model["niqe"])
                clipiqa_scores = niqe(pseudo_gt.clamp(0,1), q_metrics_model["clipiqa"])

                # print("======NIQE======>", niqe_scores)
                print("======CLIP-IQA======>", clipiqa_scores)





                # # ===== Thresholding =====

                # strong_clean_t = swinir(strong_lq)
                # strong_cond_t = teacher_cldm.prepare_condition(strong_clean_t, us_prompt)

                # t_conf = torch.full(
                #     (bs,),
                #     diffusion.num_timesteps // 2,  # mid/high noise
                #     device=device,
                #     dtype=torch.long,
                # )

                # noise = torch.randn_like(pseudo_gt_z)
                # x_t = diffusion.q_sample(
                #     x_start=pseudo_gt_z,
                #     t=t_conf,
                #     noise=noise,
                # )

                # eps_weak = teacher_cldm(
                #     x_t,
                #     t_conf,
                #     weak_cond
                # )

                # eps_strong = teacher_cldm(
                #     x_t,
                #     t_conf,
                #     strong_cond_t
                # )


                # # -------------------------
                # # Thresholding: teacher agreement weight
                # # -------------------------

                # eps_diff = (eps_weak - eps_strong).pow(2).mean(dim=[1,2,3])  # [B]

                # beta = cfg.train.beta
                # reliability = torch.exp(-beta * eps_diff)

                # keep_ratio = cfg.train.keep_ratio
                # tau = torch.quantile(reliability.detach(), 1.0 - keep_ratio)



                keep_ratio = cfg.train.keep_ratio
                tau = torch.quantile(clipiqa_scores.detach(), 1.0 - keep_ratio)
                mask = (clipiqa_scores >= tau)

                print("------>", mask)

                # -----  pseudo-vs-GT metrics (labeled only) -----  
                scaled_pseudo_gt = ((pseudo_gt + 1) / 2).clamp(0,1)
                scaled_us_gt = ((us_gt+ 1) / 2).clamp(0,1)

                psuedogt_Q_metrics = {
                    "psnr": psnr(scaled_pseudo_gt, scaled_us_gt, q_metrics_model["psnr"]).mean(),
                    "lpips": lpips(scaled_pseudo_gt, scaled_us_gt, q_metrics_model["lpips"]).mean(),
                    "clipiqa": clipiqa_scores.mean(),
                }



            # -------------------------
            # Student Path (unsupervised)
            # -------------------------


            with torch.no_grad():
                # us_z_0 = pure_student_cldm.vae_encode(pseudo_gt)
                us_z_0 = pseudo_gt_z.detach()
                strong_clean = swinir(strong_lq)
                strong_cond = pure_student_cldm.prepare_condition(strong_clean, us_prompt)
                # noise augmentation
                strong_cond_aug = copy.deepcopy(strong_cond)
                if noise_aug_timestep > 0:
                    strong_cond_aug["c_img"] = diffusion.q_sample(
                        x_start=strong_cond_aug["c_img"],
                        t=torch.randint(
                            0, noise_aug_timestep, (s_z_0.shape[0],), device=device
                        ),
                        noise=torch.randn_like(strong_cond_aug["c_img"]),
                    )
            t_unsup  = torch.randint(
                0, diffusion.num_timesteps, (s_z_0.shape[0],), device=device
            )

            unsupervised_loss = diffusion.p_losses(student_cldm, us_z_0, t_unsup, strong_cond_aug, reduction="none")

            # unsupervised_loss = unsupervised_loss.mean()
            if mask.any():
                unsupervised_loss = unsupervised_loss[mask].mean()
            else:
                # no reliable pseudo-labels in this batch
                unsupervised_loss = 0.0 * unsupervised_loss.mean()


            loss = supervised_loss + cfg.train.us_lambda * unsupervised_loss

            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()

            accelerator.wait_for_everyone()


            # -------------------------
            # EMA update
            # -------------------------
            if mask.any():
                ema_distance = ema_update(
                    accelerator.unwrap_model(teacher_cldm),
                    accelerator.unwrap_model(student_cldm),
                    decay=cfg.train.ema_alpha
                )
                step_ema.append(ema_distance)




            global_step += 1
            step_loss.append(loss.item())
            

            for key, val in psuedogt_Q_metrics.items(): 
                step_pgt_q[key].append(val)


            step_supervised_loss.append(supervised_loss.item())
            step_unsupervised_loss.append(unsupervised_loss.item())
            epoch_loss.append(loss.item())
            epoch_supervised_loss.append(supervised_loss.item())
            epoch_unsupervised_loss.append(unsupervised_loss.item())
            pbar.update(1)
            pbar.set_description(
                f"Epoch: {epoch:04d}, Global Step: {global_step:07d}, Loss: {loss.item():.6f}"
            )

            # Log loss values:
            if global_step % cfg.train.log_every == 0 and global_step > 0:
                # Gather values from all processes
                avg_loss = (
                    accelerator.gather(
                        torch.tensor(step_loss, device=device).unsqueeze(0)
                    )
                    .mean()
                    .item()
                )
                step_loss.clear()
                if accelerator.is_main_process:
                    writer.add_scalar("loss/loss_simple_step", avg_loss, global_step)

                avg_supervised_loss = (
                    accelerator.gather(
                        torch.tensor(step_supervised_loss, device=device).unsqueeze(0)
                    )
                    .mean()
                    .item()
                )
                step_supervised_loss.clear()
                if accelerator.is_main_process:
                    writer.add_scalar("loss/supervised_loss_simple_step", avg_supervised_loss, global_step)


                avg_unsupervised_loss = (
                    accelerator.gather(
                        torch.tensor(step_unsupervised_loss, device=device).unsqueeze(0)
                    )
                    .mean()
                    .item()
                )
                step_unsupervised_loss.clear()
                if accelerator.is_main_process:
                    writer.add_scalar("loss/unsupervised_loss_simple_step", avg_unsupervised_loss, global_step)


                avg_ema = (
                    accelerator.gather(
                        torch.tensor(step_ema, device=device).unsqueeze(0)
                    )
                    .mean()
                    .item()
                )
                step_ema.clear()
                if accelerator.is_main_process:
                    writer.add_scalar("EMA/step_ema", avg_ema, global_step)
                
                for k, v in step_pgt_q.items():
                    avg_q = (
                        accelerator.gather(
                            torch.tensor(v, device=device).unsqueeze(0)
                        )
                        .mean()
                        .item()
                    )
                    v.clear()
                    if accelerator.is_main_process:
                        writer.add_scalar(f"psuedo_gt/step_{k}", avg_q, global_step)

                # keep_fraction = mask.float().mean()

                # if accelerator.is_main_process:
                    # writer.add_scalar("ssl/keep_fraction", keep_fraction, global_step)
                    # writer.add_scalar("ssl/reliability_mean", reliability.mean(), global_step)





            # Save checkpoint:
            if global_step % cfg.train.ckpt_every == 0 and global_step > 0:
                if accelerator.is_main_process:
                    student_state = accelerator.unwrap_model(student_cldm).controlnet.state_dict()
                    teacher_state = accelerator.unwrap_model(teacher_cldm).controlnet.state_dict()

                    ckpt = {
                        "step": global_step,
                        "student_controlnet": student_state,
                        "teacher_controlnet": teacher_state,
                        "ema_alpha": cfg.train.ema_alpha,
                        "us_lambda": cfg.train.us_lambda,
                    }

                    ckpt_path = os.path.join(ckpt_dir, f"SSL_{global_step:07d}.pt")
                    torch.save(ckpt, ckpt_path)



            if global_step % cfg.val.val_every == 0 and global_step > 0:
                metrics = run_validation(
                    accelerator=accelerator,
                    teacher_cldm=teacher_cldm,
                    swinir=swinir,
                    sampler=sampler,
                    diffusion=diffusion,
                    val_loader=val_labeled_loader,
                    device=device,
                    lpips_fn=q_metrics_model["lpips"],
                    psnr_fn=q_metrics_model["psnr"],
                    steps=cfg.val.steps,          
                    cfg_scale=cfg.val.cfg_scale,
                    writer=writer if accelerator.is_main_process else None,
                    global_step=global_step,
                    save_dir=os.path.join(exp_dir, "best_ckpts"),
                    best_tracker=cfg.val.best_tracker,
                    save_metric="psnr",           
                    log_images=True,
                )



            if global_step % cfg.train.image_every == 0 or global_step == 1:
                N = 8

                # Supervised
                log_s_clean = s_clean[:N]
                log_s_cond = {k: v[:N] for k, v in s_cond.items()}
                log_s_gt, log_s_lq = s_gt[:N], s_lq[:N]
                student_cldm.eval()
                with torch.no_grad():
                    s_z = sampler.sample(
                        model=student_cldm,
                        device=device,
                        steps=50,
                        x_size=(len(log_s_gt), *s_z_0.shape[1:]),
                        cond=log_s_cond,
                        uncond=None,
                        cfg_scale=1.0,
                        progress=accelerator.is_main_process,
                    )
                    if accelerator.is_main_process:
                        for tag, image in [
                            ("image/s_samples", (pure_student_cldm.vae_decode(s_z) + 1) / 2),
                            ("image/s_gt", (log_s_gt + 1) / 2),
                            ("image/s_lq", log_s_lq),
                            ("image/s_condition", log_s_clean),
                            (
                                "image/s_condition_decoded",
                                (pure_student_cldm.vae_decode(log_s_cond["c_img"]) + 1) / 2,
                            ),
                        ]:
                            writer.add_image(tag, make_grid(image, nrow=4), global_step)
                
                
                # Unsupervised
                log_weak_clean = weak_clean[:N]
                log_strong_clean = strong_clean[:N]

                log_weak_cond = {k: v[:N] for k, v in weak_cond.items()}
                log_strong_cond = {k: v[:N] for k, v in strong_cond.items()}

                log_strong_lq, log_weak_lq, log_us_lq = strong_lq[:N], weak_lq[:N], us_lq[:N]



                log_pseudo_gt = pseudo_gt[:N]
                
                with torch.no_grad():
                    us_z = sampler.sample(
                        model=student_cldm,
                        device=device,
                        steps=50,
                        x_size=(len(log_pseudo_gt), *pseudo_gt_z.shape[1:]),
                        cond=log_strong_cond,
                        uncond=None,
                        cfg_scale=1.0,
                        progress=accelerator.is_main_process,
                    )
                    if accelerator.is_main_process:
                        for tag, image in [
                            ("image/us_samples", (student_cldm.vae_decode(us_z) + 1) / 2),
                            ("image/pseudo_gt", (log_pseudo_gt + 1) / 2),
                            ("image/us_lq", log_us_lq),
                            ("image/weak_lq", log_weak_lq),
                            ("image/strong_lq", log_strong_lq),
                            ("image/weak_condition", log_weak_clean),
                            ("image/strong_condition", log_strong_clean),
                            (
                                "image/weak_condition_decoded",
                                (pure_student_cldm.vae_decode(log_weak_cond["c_img"]) + 1) / 2,
                            ),
                            (
                                "image/strong_condition_decoded",
                                (pure_student_cldm.vae_decode(log_strong_cond["c_img"]) + 1) / 2,
                            ),
                        ]:
                            writer.add_image(tag, make_grid(image, nrow=4), global_step)
                
                student_cldm.train()



            accelerator.wait_for_everyone()
            if global_step == max_steps:
                break

        pbar.close()
        epoch += 1
        avg_epoch_loss = (
            accelerator.gather(torch.tensor(epoch_loss, device=device).unsqueeze(0))
            .mean()
            .item()
        )
        epoch_loss.clear()
        if accelerator.is_main_process:
            writer.add_scalar("loss/loss_simple_epoch", avg_epoch_loss, global_step)

        avg_epoch_supervised_loss = (
            accelerator.gather(torch.tensor(epoch_supervised_loss, device=device).unsqueeze(0))
            .mean()
            .item()
        )
        epoch_supervised_loss.clear()
        if accelerator.is_main_process:
            writer.add_scalar("loss/supervised_loss_simple_epoch", avg_epoch_supervised_loss, global_step)


        avg_epoch_unsupervised_loss = (
            accelerator.gather(torch.tensor(epoch_unsupervised_loss, device=device).unsqueeze(0))
            .mean()
            .item()
        )
        epoch_unsupervised_loss.clear()
        if accelerator.is_main_process:
            writer.add_scalar("loss/unsupervised_loss_simple_epoch", avg_epoch_unsupervised_loss, global_step)

    if accelerator.is_main_process:
        print("done!")
        writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args)
