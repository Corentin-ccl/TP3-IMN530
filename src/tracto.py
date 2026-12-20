import random
import numpy as np
from dipy.io.stateful_tractogram import StatefulTractogram, Space, Origin
from dipy.io.streamline import save_tractogram


def generate_seeds(seeding_mask, n_seeds, noise=0.5, seed=42):
    random.seed(seed)
    coords = np.argwhere(seeding_mask).tolist()
    chosen = random.choices(coords, k=n_seeds)
    chosen = np.array(chosen, dtype=np.float32)

    jitter = [
        [random.uniform(-noise, noise), random.uniform(-noise, noise), random.uniform(-noise, noise)]
        for _ in range(n_seeds)
    ]
    jitter = np.array(jitter, dtype=np.float32)
    return chosen + jitter


def track(peaks, seeds, tracking_mask, step_voxel, max_angle, max_steps, sign=1, epsilon=1e-6):
    n = len(seeds)
    shape = np.array(tracking_mask.shape, dtype=np.int32)
    cos_thresh = np.cos(np.deg2rad(max_angle))

    traj = np.zeros((n, max_steps + 1, 3), dtype=np.float32)
    traj[:, 0, :] = seeds
    lengths = np.ones(n, dtype=np.int32)

    pos = seeds.copy()
    index = np.clip(np.rint(pos).astype(np.int32), 0, shape - 1)
    previous_dir = sign * peaks[index[:, 0], index[:, 1], index[:, 2]]
    active = np.linalg.norm(previous_dir, axis=1) > epsilon

    for step in range(1, max_steps + 1):
        if not np.any(active):
            break

        next_pos = pos + previous_dir * step_voxel
        next_idx = np.rint(next_pos).astype(np.int32)

        in_bounds = np.all((next_idx >= 0) & (next_idx < shape), axis=1)
        safe_idx = np.clip(next_idx, 0, shape - 1)
        in_mask = tracking_mask[safe_idx[:, 0], safe_idx[:, 1], safe_idx[:, 2]]

        current_dir = peaks[safe_idx[:, 0], safe_idx[:, 1], safe_idx[:, 2]]
        good_dir = np.linalg.norm(current_dir, axis=1) > epsilon

        dot = np.sum(current_dir * previous_dir, axis=1)
        current_dir = np.where((dot < 0)[:, None], -current_dir, current_dir)
        angle_ok = np.abs(dot) >= cos_thresh

        # Critère d'arrêt
        active = active & in_bounds & in_mask & good_dir & angle_ok

        pos[active] = next_pos[active]
        previous_dir[active] = current_dir[active]
        traj[active, step] = next_pos[active]
        lengths[active] = step + 1

    return traj, lengths


def tractography(peaks, fa, voxel_sizes, treshold_fa, treshold_track, step, max_angle, min_length, max_length, n_seeds=100_000, batch_size=10_000):
    seed_mask = fa >= treshold_fa
    track_mask = fa >= treshold_track

    seeds = generate_seeds(seed_mask, n_seeds)
    step_voxel = (step / np.array(voxel_sizes, dtype=np.float32))
    max_steps = int(max_length / (2.0 * step))
    min_pts = max(2, int(min_length / step))

    streamlines = []
    for start in range(0, n_seeds, batch_size):
        batch = seeds[start : start + batch_size]

        fwd_traj, fwd_len = track(peaks, batch, track_mask, step_voxel, max_angle, max_steps, sign=+1)
        bwd_traj, bwd_len = track(peaks, batch, track_mask, step_voxel, max_angle, max_steps, sign=-1)

        print(f"{start + 1}/{n_seeds} seeds")
        for i in range(len(batch)):
            if (bwd_len[i] + fwd_len[i] - 1) >= min_pts:
                backward_pts = bwd_traj[i, 1 : bwd_len[i]][: : -1]
                forward_pts = fwd_traj[i, : fwd_len[i]]
                streamlines.append(np.vstack([backward_pts, forward_pts]))

    return streamlines


def save_streamlines(streamlines, ref_img, out_dir):
    sft = StatefulTractogram(streamlines, ref_img, Space.VOX, origin=Origin.NIFTI)
    save_tractogram(sft, out_dir + "/tractogram.tck")