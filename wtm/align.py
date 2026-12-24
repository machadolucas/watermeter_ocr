"""Warp a frame onto the reference photo."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np


def alignment_quality_ok(M, inlier_mask, n_good, shape_hw, cfg):
    """RANSAC fit gate: enough inliers, a sane inlier ratio, bounded shift."""
    inliers = int(np.count_nonzero(inlier_mask)) if inlier_mask is not None else 0
    if inliers < getattr(cfg, "min_inliers", 25):
        return False
    if n_good <= 0 or inliers / n_good < getattr(cfg, "min_inlier_ratio", 0.5):
        return False
    h, w = shape_hw
    frac = getattr(cfg, "max_translation_frac", 0.10)
    if abs(float(M[0, 2])) > frac * w or abs(float(M[1, 2])) > frac * h:
        return False
    return True


class Aligner:
    def __init__(self,cfg,log):
        self.cfg=cfg; self.log=log
        self.ref_img=None; self.ref_gray=None; self.mask=None
        self.kpR=None; self.descR=None
        self.orb=cv2.ORB_create(nfeatures=self.cfg.nfeatures)
    def ensure_reference(self,img):
        if self.ref_img is not None: return True
        p=os.path.expanduser(self.cfg.reference_path)
        if os.path.exists(p):
            self.ref_img=cv2.imread(p,cv2.IMREAD_COLOR)
            if self.ref_img is None: self.log.error("Cannot read reference"); return False
        else:
            os.makedirs(os.path.dirname(p),exist_ok=True)
            cv2.imwrite(p,img); self.ref_img=img.copy()
            self.log.info(f"Saved first frame as reference: {p}")
        self.ref_gray=cv2.cvtColor(self.ref_img,cv2.COLOR_BGR2GRAY)
        self._build_mask(self.ref_img.shape[1], self.ref_img.shape[0])
        self.kpR,self.descR=self.orb.detectAndCompute(self.ref_gray,self.mask)
        return True
    def _build_mask(self,W,H):
        if not self.cfg.use_mask: self.mask=None; return
        m=np.zeros((H,W),dtype=np.uint8)
        for x,y,w,h in self.cfg.anchor_rois:
            ax,ay,aw,ah=int(x*W),int(y*H),int(w*W),int(h*H)
            cv2.rectangle(m,(ax,ay),(ax+aw,ay+ah),255,-1)
        self.mask=m
    def align(self,img):
        if not self.ensure_reference(img): return img,None,False
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        # The mask is sized for the reference frame. If the incoming frame has
        # a different shape (e.g. ESP32 resolution changed), cv2.detectAndCompute
        # would raise; detect a shape mismatch and fall through without a mask
        # rather than crash.
        mask = self.mask
        if mask is not None and mask.shape[:2] != gray.shape[:2]:
            self.log.warning(
                f"Incoming frame {gray.shape[:2]} != reference {mask.shape[:2]}; "
                "aligning without anchor mask this cycle"
            )
            mask = None
        kpC,descC=self.orb.detectAndCompute(gray,mask)
        if descC is None or self.descR is None or len(kpC)<10 or len(self.kpR)<10: return img,None,False
        bf=cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches=bf.knnMatch(self.descR,descC,k=2)
        good=[p[0] for p in matches if len(p)==2 and p[0].distance < self.cfg.ratio_test*p[1].distance]
        if len(good) < self.cfg.min_matches: return img,None,False
        src=np.float32([ self.kpR[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        dst=np.float32([ kpC[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
        if self.cfg.warp_mode=="similarity":
            M,inl=cv2.estimateAffinePartial2D(dst,src,method=cv2.RANSAC,ransacReprojThreshold=self.cfg.ransac_thresh_px)
        else:
            M,inl=cv2.estimateAffine2D(dst,src,method=cv2.RANSAC,ransacReprojThreshold=self.cfg.ransac_thresh_px)
        if M is None: return img,None,False
        if not alignment_quality_ok(M, inl, len(good), gray.shape[:2], self.cfg):
            return img,None,False
        a,b=M[0,0],M[0,1]; scale=(a*a+b*b)**0.5; rot=math.degrees(math.atan2(b,a))
        if abs(scale-1.0)>self.cfg.max_scale_change or abs(rot)>self.cfg.max_rotation_deg:
            return img,None,False
        aligned=cv2.warpAffine(img,M,(self.ref_img.shape[1],self.ref_img.shape[0]),flags=cv2.INTER_LINEAR)
        if self.cfg.write_debug_aligned:
            cv2.imwrite(os.path.expanduser("~/watermeter/aligned_last.jpg"), aligned)
        return aligned,M,True
