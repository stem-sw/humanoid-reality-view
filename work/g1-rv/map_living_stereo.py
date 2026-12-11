"""Reconstruct an oriented point map from calibrated, rectified RGB pairs."""
from argparse import ArgumentParser
from pathlib import Path
import time

import cv2
import numpy as np


def matcher(minimum):
    return cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=128,
            blockSize=5, P1=8*25*3, P2=32*25*3, disp12MaxDiff=1,
            preFilterCap=31, uniquenessRatio=9, speckleWindowSize=80,
            speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def reconstruct(source, destination):
    start = time.perf_counter()
    cv2.setNumThreads(4)
    with np.load(source) as data:
        frames, origins, rotations = (data[k] for k in ('rgb','origins','rotations'))
        focal, baseline = float(data['focal']), float(data['baseline'])
    _, _, h, w, _ = frames.shape
    y, x = np.indices((h,w))
    rays = np.stack(((x+.5-w/2)/focal,(h/2-.5-y)/focal,-np.ones_like(x)),axis=-1)
    forward, reverse = matcher(0), matcher(-128)
    observations = []
    depth_maps = []
    for (left,right), origin, rotation in zip(frames, origins, rotations):
        disparity = forward.compute(left,right).astype('f')/16
        rdisp = reverse.compute(right,left).astype('f')/16
        rx = np.rint(x-disparity).astype(int)
        ok = (rx>=0)&(rx<w)&(disparity>focal*baseline/12)&(disparity<focal*baseline/.35)
        ok &= np.abs(disparity+rdisp[y,np.clip(rx,0,w-1)])<=.75
        z = focal*baseline / np.maximum(disparity,1.)
        xyz = origin + (rays*z[:,:,None]) @ rotation.T
        du, dv = np.roll(xyz,-1,1)-xyz, np.roll(xyz,-1,0)-xyz
        normals = np.cross(du,dv)
        normals /= np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-9)
        ok &= np.roll(ok,-1,axis=1)&np.roll(ok,-1,axis=0)
        ok &= (np.linalg.norm(du,axis=2)<.10)&(np.linalg.norm(dv,axis=2)<.10)
        depth_maps.append(np.where(ok, z, 0).astype("f"))
        sample = np.s_[1:-1:2,1:-1:2]
        valid = ok[sample]
        observations.append(np.column_stack((xyz[sample][valid],left[sample][valid]/255.,normals[sample][valid])).astype('f'))
    # Reproject into independent stations. A nearer candidate in clear sight of
    # a deeper stereo surface contradicts that observation. An occluded one does not.
    verified = []
    for i, points in enumerate(observations):
        agrees = np.zeros(len(points), dtype=int)
        contradicts = np.zeros_like(agrees)
        for j, (center, basis) in enumerate(zip(origins, rotations)):
            if np.linalg.norm(center - origins[i]) < .40:
                continue
            rel = (points[:,:3] - center) @ basis
            distance = -rel[:,2]
            den = np.maximum(.001, distance)
            col = np.rint(w/2-.5 + focal*rel[:,0]/den).astype(int)
            row = np.rint(h/2-.5 - focal*rel[:,1]/den).astype(int)
            inside = (distance>.35)&(col>=0)&(col<w)&(row>=0)&(row<h)
            idx = np.flatnonzero(inside)
            observed = depth_maps[j][row[idx],col[idx]]
            margin = .035 + .005 * distance[idx]**2
            agrees[idx] += (observed>0) & (np.abs(observed-distance[idx]) < margin)
            contradicts[idx] += observed > distance[idx] + margin
        verified.append(points[(agrees>=1) & (agrees>contradicts)])
    all_points = np.concatenate(verified)
    voxel = .019
    cells = np.floor(all_points[:,:3]/voxel).astype('i4')
    _, ids = np.unique(cells,axis=0,return_inverse=True)
    order=np.argsort(ids,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(ids[order]))+1]
    counts=np.diff(np.r_[starts,len(ids)])
    fused=np.add.reduceat(all_points[order],starts,axis=0)/counts[:,None]
    fused=fused[counts>=2]
    fused[:,6:]/=np.maximum(np.linalg.norm(fused[:,6:],axis=1,keepdims=True),1e-9)
    if not len(fused) or not np.isfinite(fused).all():
        raise ValueError('Stereo matching produced no usable map')
    np.save(destination,fused.astype('f'))
    print(f'{len(frames)} pairs, {len(all_points)} observations, {len(fused)} splats, {time.perf_counter()-start:.3f}s')


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    reconstruct(args.source,args.destination)
