# app.py
# Streamlit single-file app:
#   - PSF: physically correct (uses true diameter_mm, NA, wavelength, phase thickness)
#   - 3D: schematic only (plate radius forced to 40 um; wavefront diameter = plate radius; beam volume elongated)
#
# Run:
#   streamlit run app.py
#
# Files expected in the same folder:
#   - run_meta.json
#   - h_product.csv

import json
import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt


# =========================
# I/O + Meta
# =========================
@st.cache_data(show_spinner=False)
def load_meta(meta_path: str) -> dict:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data(show_spinner=False)
def load_height_nm(h_csv_path: str) -> np.ndarray:
    return np.loadtxt(h_csv_path, delimiter=",").astype(np.float32)

def get_n_from_meta(meta: dict, wv_nm: float) -> float:
    wv = int(round(wv_nm))
    if wv == 639:
        candidates = ["n1_639nm", "n_639nm", "n639nm", "n639"]
    elif wv == 515:
        candidates = ["n2_515nm", "n_515nm", "n515nm", "n515"]
    else:
        candidates = [f"n_{wv}nm", f"n{wv}nm"]

    for k in candidates:
        if k in meta:
            return float(meta[k])

    # fallback scan
    for k, v in meta.items():
        if isinstance(v, (int, float)) and ("n" in k.lower()) and (str(wv) in k):
            return float(v)

    raise KeyError(f"Cannot find refractive index for {wv_nm} nm in run_meta.json.")

def h2pi_nm_from_n(wv_nm: float, n: float, n_env: float = 1.0) -> float:
    # thickness for 2π: t = λ/(n-n_env)
    return float(wv_nm) / max(1e-9, (n - n_env))

def phase_from_thickness_nm(t_nm: torch.Tensor, wv_nm: float, n: float, n_env: float = 1.0) -> torch.Tensor:
    # φ = 2π (n-n_env) t / λ
    return 2.0 * math.pi * (n - n_env) * (t_nm / float(wv_nm))


# =========================
# Resampling / Coordinates (PHYSICAL for PSF)
# =========================
def upsample_nearest(h_nm: np.ndarray, N: int, device: str) -> torch.Tensor:
    h = torch.from_numpy(h_nm)[None, None]  # [1,1,H,W]
    h_up = F.interpolate(h, size=(N, N), mode="nearest")[0, 0].to(device)
    return h_up

def make_xy_mm(N: int, diameter_mm: float, device: str):
    dx_mm = float(diameter_mm) / int(N)
    x = (torch.arange(N, device=device) - N / 2) * dx_mm
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    rr = torch.sqrt(xx**2 + yy**2)
    return xx, yy, rr, dx_mm

def disk_mask_mm(N: int, diameter_mm: float, device: str):
    xx, yy, rr, dx_mm = make_xy_mm(N, diameter_mm, device)
    mask = (rr <= (diameter_mm / 2.0)).float()
    return mask, xx, yy, dx_mm


# =========================
# Non-wrap shift
# =========================
def shift_nwrap(x: torch.Tensor, shift_px_y: int, shift_px_x: int, fill: float = 0.0) -> torch.Tensor:
    H, W = x.shape
    out = torch.full_like(x, fill)

    ys0 = max(0, shift_px_y); ys1 = min(H, H + shift_px_y)
    xs0 = max(0, shift_px_x); xs1 = min(W, W + shift_px_x)

    yt0 = max(0, -shift_px_y); yt1 = yt0 + (ys1 - ys0)
    xt0 = max(0, -shift_px_x); xt1 = xt0 + (xs1 - xs0)

    if (ys1 - ys0) > 0 and (xs1 - xs0) > 0:
        out[ys0:ys1, xs0:xs1] = x[yt0:yt1, xt0:xt1]
    return out


# =========================
# Tilt projection (engineering approx, beam plane) for PSF
# =========================
def tilt_projection_nearest(img: torch.Tensor, tilt_x_deg: float, tilt_y_deg: float) -> torch.Tensor:
    tx = math.radians(float(tilt_x_deg))
    ty = math.radians(float(tilt_y_deg))
    sx = math.cos(tx) if abs(tilt_x_deg) > 1e-9 else 1.0
    sy = math.cos(ty) if abs(tilt_y_deg) > 1e-9 else 1.0

    H, W = img.shape
    device = img.device
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing="ij",
    )
    grid = torch.stack([xx / sx, yy / sy], dim=-1)[None]  # [1,H,W,2]
    out = F.grid_sample(img[None, None], grid, mode="nearest",
                        padding_mode="zeros", align_corners=True)[0, 0]
    return out

def tilt_thickness_scale(tilt_x_deg: float, tilt_y_deg: float) -> float:
    # /cos correction for thickness along beam direction; cos ≈ cos(tx)*cos(ty)
    tx = math.radians(float(tilt_x_deg))
    ty = math.radians(float(tilt_y_deg))
    cos_t = max(1e-6, math.cos(tx) * math.cos(ty))
    return 1.0 / cos_t


# =========================
# Beam-domain thickness for PSF (physical)
# =========================
def build_beam_domain_thickness_nm(
    h_relief_nm: torch.Tensor,
    diameter_mm: float,
    decenter_mm: Tuple[float, float],
    tilt_deg: Tuple[float, float],
    substrate_thickness_um: float,
    height_bias_um: float,
):
    """
    Returns:
      t_beam_nm : [N,N] thickness in beam coordinates (zeros outside projected plate)
      m_beam    : [N,N] presence mask in beam coords
      dx_mm     : sampling in plate plane (mm/pix)
    """
    device = h_relief_nm.device
    N = int(h_relief_nm.shape[0])
    m0, _, _, dx_mm = disk_mask_mm(N, diameter_mm, device=device)

    base_nm = (float(substrate_thickness_um) + float(height_bias_um)) * 1000.0
    t0_nm = (h_relief_nm + base_nm) * m0  # plate coords

    # tilt projection (beam plane)
    t_proj = tilt_projection_nearest(t0_nm, float(tilt_deg[0]), float(tilt_deg[1]))
    m_proj = tilt_projection_nearest(m0,   float(tilt_deg[0]), float(tilt_deg[1]))

    # thickness /cos
    t_proj = t_proj * float(tilt_thickness_scale(float(tilt_deg[0]), float(tilt_deg[1])))

    # decenter (no-wrap)
    sx_px = int(round(float(decenter_mm[0]) / float(dx_mm)))
    sy_px = int(round(float(decenter_mm[1]) / float(dx_mm)))
    t_shift = shift_nwrap(t_proj, shift_px_y=sy_px, shift_px_x=sx_px, fill=0.0)
    m_shift = shift_nwrap(m_proj, shift_px_y=sy_px, shift_px_x=sx_px, fill=0.0)

    m_beam = (m_shift > 0.5).float()
    t_beam_nm = t_shift * m_beam
    return t_beam_nm, m_beam, float(dx_mm)


# =========================
# Incident amplitude for PSF (physical): Super-Gaussian, beam diameter = plate/2
# =========================
def make_supergaussian_amp_mm(
    N: int,
    diameter_mm: float,
    device: str,
    beam_diameter_ratio: float = 0.5,  # beam diameter = ratio * plate diameter
    order_m: float = 10.0,
    hard_clip: bool = True,
):
    """
    A(r)=exp(-(r/w)^(2m)), with w=R_beam (so A(R_beam)=exp(-1))
    beam radius R_beam = (ratio * D)/2 = D*ratio/2
    """
    xx, yy, rr, dx_mm = make_xy_mm(N, diameter_mm, device=device)
    R_beam = float(diameter_mm) * float(beam_diameter_ratio) / 2.0
    w = max(1e-12, R_beam)
    A = torch.exp(- (rr / w) ** (2.0 * float(order_m)))
    if hard_clip:
        A = A * (rr <= R_beam).float()
    return A, xx, yy, float(dx_mm), float(R_beam)


# =========================
# PSF: supersample in fixed physical window (fractional-bin sampling via pupil ramp)
# =========================
def _fft_psf_intensity(U: torch.Tensor, Npad: int) -> torch.Tensor:
    N = U.shape[-1]
    pad = (Npad - N) // 2
    U_pad = F.pad(U, (pad, pad, pad, pad))
    FU = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(U_pad)))
    return (FU.abs() ** 2)

def psf_supersample_patch(
    U: torch.Tensor,
    xx_mm: torch.Tensor,
    yy_mm: torch.Tensor,
    dx_pupil_mm: float,
    wv_nm: float,
    NA: float,
    pad_factor: int,
    up: int,
    crop_half_width_um: float,
):
    """
    Physical mapping:
      f ≈ D/(2*NA), D = N*dx_pupil_mm
      dx_focal = λ f /(Npad * dx_pupil)
    Supersampling:
      Multiply pupil with exp(-i2π(δu x + δv y)) to shift FT sampling fractionally.
      Interleave up×up shifted PSFs to get denser sampling within a fixed crop window.
    """
    device = U.device
    N = int(U.shape[-1])
    Npad = int(pad_factor) * N

    D_mm = float(N) * float(dx_pupil_mm)
    f_mm = D_mm / (2.0 * max(1e-9, float(NA)))

    wv_mm = float(wv_nm) * 1e-6
    dx_base_um = (wv_mm * f_mm) / (float(Npad) * float(dx_pupil_mm)) * 1000.0  # mm->um

    r = max(int(round(float(crop_half_width_um) / float(dx_base_um))), 1)
    M = 2 * r + 1
    c0 = Npad // 2

    Mh = int(up) * M
    psf_hi = torch.zeros((Mh, Mh), device=device, dtype=torch.float32)

    du = 1.0 / (float(Npad) * float(dx_pupil_mm))  # cycles/mm per bin
    two_pi = 2.0 * math.pi

    for sy in range(int(up)):
        for sx in range(int(up)):
            delta_u = (sx / float(up)) * du
            delta_v = (sy / float(up)) * du
            ramp = torch.exp((-1j) * two_pi * (delta_u * xx_mm + delta_v * yy_mm))
            I = _fft_psf_intensity(U * ramp, Npad)
            patch = I[c0 - r : c0 + r + 1, c0 - r : c0 + r + 1].real.float()
            psf_hi[sy::int(up), sx::int(up)] = patch

    psf_hi = psf_hi / (psf_hi.sum() + 1e-12)

    dx_hi_um = dx_base_um / float(up)
    center = float(up) * (M - 1) / 2.0
    coord_um = (torch.arange(Mh, device=device) - center) * dx_hi_um

    info = {
        "f_mm": f_mm,
        "dx_base_um": dx_base_um,
        "dx_hi_um": dx_hi_um,
        "Npad": Npad,
        "M_base": M,
    }
    return psf_hi, coord_um, info


# ============================================================
# 3D VIS (SCHEMATIC): everything in um, plate radius fixed 40um
# ============================================================
def rotation_matrix_xyz_np(tx_deg=0.0, ty_deg=0.0, tz_deg=0.0):
    ax, ay, az = map(lambda v: math.radians(float(v)), [tx_deg, ty_deg, tz_deg])
    Rx = np.array([[1,0,0],[0,math.cos(ax),-math.sin(ax)],[0,math.sin(ax),math.cos(ax)]], np.float32)
    Ry = np.array([[math.cos(ay),0,math.sin(ay)],[0,1,0],[-math.sin(ay),0,math.cos(ay)]], np.float32)
    Rz = np.array([[math.cos(az),-math.sin(az),0],[math.sin(az),math.cos(az),0],[0,0,1]], np.float32)
    return (Rz @ Ry @ Rx)

def apply_R_about_pivot_np(X, Y, Z, R, pivot_xyz):
    px, py, pz = pivot_xyz
    pts = np.stack([X.reshape(-1)-px, Y.reshape(-1)-py, Z.reshape(-1)-pz], axis=1)
    pts2 = pts @ R.T
    X2 = pts2[:,0].reshape(X.shape) + px
    Y2 = pts2[:,1].reshape(Y.shape) + py
    Z2 = pts2[:,2].reshape(Z.shape) + pz
    return X2, Y2, Z2

def make_disk_surfaces_cartesian_um(
    h_relief_nm: torch.Tensor,
    plate_radius_um: float,
    z_bottom_um: float,
    substrate_thickness_um: float,
    height_bias_um: float,
    grid: int = 180,
    relief_exag: float = 1.0,
):
    """
    Schematic plate solid:
      - X,Y in um, radius fixed to plate_radius_um
      - Z in um
      - Outside disk -> NaN to avoid plotly artifacts
      - Relief sampled nearest from h_relief_nm (preserves steps)
    """
    if hasattr(h_relief_nm, "detach"):
        h_nm = h_relief_nm.detach().cpu().numpy()
    else:
        h_nm = np.array(h_relief_nm, dtype=np.float32)

    R = float(plate_radius_um)
    x = np.linspace(-R, R, int(grid))
    y = np.linspace(-R, R, int(grid))
    X, Y = np.meshgrid(x, y, indexing="xy")
    RR = np.sqrt(X**2 + Y**2)
    mask = RR <= R

    # nearest resample from original square map (normalized coords)
    N0 = int(h_nm.shape[0])
    ix = np.clip(((X / R + 1) * 0.5 * (N0 - 1)).round().astype(int), 0, N0 - 1)
    iy = np.clip(((Y / R + 1) * 0.5 * (N0 - 1)).round().astype(int), 0, N0 - 1)
    Hrel_um = h_nm[iy, ix] * 1e-3  # nm -> um

    base_um = float(substrate_thickness_um) + float(height_bias_um)
    Zbot = np.full_like(X, float(z_bottom_um), dtype=np.float32)
    Ztop = float(z_bottom_um) + base_um + float(relief_exag) * Hrel_um

    # NaN outside
    X2 = np.where(mask, X, np.nan)
    Y2 = np.where(mask, Y, np.nan)
    Ztop2 = np.where(mask, Ztop, np.nan)
    Zbot2 = np.where(mask, Zbot, np.nan)
    return X2, Y2, Ztop2, Zbot2

def make_sidewall_from_boundary_um(
    h_relief_nm: torch.Tensor,
    plate_radius_um: float,
    z_bottom_um: float,
    substrate_thickness_um: float,
    height_bias_um: float,
    Nz: int = 60,
    Nt: int = 260,
    relief_exag: float = 1.0,
):
    """
    Sidewall ring in um (schematic)
    """
    if hasattr(h_relief_nm, "detach"):
        h_nm = h_relief_nm.detach().cpu().numpy()
    else:
        h_nm = np.array(h_relief_nm, dtype=np.float32)

    R = float(plate_radius_um)
    th = np.linspace(0, 2*np.pi, int(Nt), endpoint=False)
    x_ring = R * np.cos(th)
    y_ring = R * np.sin(th)

    N0 = int(h_nm.shape[0])
    ix = np.clip(((x_ring / R + 1) * 0.5 * (N0 - 1)).round().astype(int), 0, N0 - 1)
    iy = np.clip(((y_ring / R + 1) * 0.5 * (N0 - 1)).round().astype(int), 0, N0 - 1)
    Hrel_um = h_nm[iy, ix] * 1e-3

    base_um = float(substrate_thickness_um) + float(height_bias_um)
    z_top_ring = float(z_bottom_um) + base_um + float(relief_exag) * Hrel_um

    k = np.linspace(0.0, 1.0, int(Nz))[:, None]
    Xside = np.repeat(x_ring[None, :], int(Nz), axis=0)
    Yside = np.repeat(y_ring[None, :], int(Nz), axis=0)
    Zside = (1 - k) * float(z_bottom_um) + k * z_top_ring[None, :]
    return Xside, Yside, Zside

def make_supergaussian_volume_um(
    beam_radius_um: float,
    z0_um: float,
    z_span_um: float,
    wr_um: float,
    wz_um: float,
    mr: float = 8.0,
    mz: float = 6.0,
    grid_xy: int = 58,
    grid_z: int = 48,
):
    """
    3D super-gaussian intensity volume for plotly Isosurface (all in um)
    """
    x = np.linspace(-beam_radius_um, beam_radius_um, int(grid_xy))
    y = np.linspace(-beam_radius_um, beam_radius_um, int(grid_xy))
    z = np.linspace(z0_um - z_span_um/2.0, z0_um + z_span_um/2.0, int(grid_z))
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")
    R = np.sqrt(X**2 + Y**2)

    Ir = np.exp(- (R / max(1e-9, wr_um)) ** (2.0 * float(mr)))
    Iz = np.exp(- (np.abs(Z - z0_um) / max(1e-9, wz_um)) ** (2.0 * float(mz)))
    I = (Ir * Iz).astype(np.float32)
    return X.astype(np.float32), Y.astype(np.float32), Z.astype(np.float32), I

def make_wavefront_disk_surface_from_phase_um(
    phi_beam: torch.Tensor,
    plate_radius_um: float,
    z_plane_um: float,
    wv_nm: float,
    beam_diameter_ratio: float = 0.5,
    grid: int = 150,
    wavefront_exag: float = 400.0,
    show_piston: bool = True,
):
    """
    Wavefront disk (schematic): X,Y,Z in um.
    Beam diameter = ratio * plate diameter -> beam radius = ratio * plate_radius.
    """
    device = phi_beam.device
    N = int(phi_beam.shape[0])

    # Build beam mask in the BEAM coordinates using physical sampling in mm (just for selecting piston)
    # We only use it to remove piston consistently, not for geometry.
    # Use a normalized rr in [-1,1] based on plate disk (same size as phi map).
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, N, device=device),
        torch.linspace(-1, 1, N, device=device),
        indexing="ij",
    )
    rr_norm = torch.sqrt(xx**2 + yy**2)
    R_beam_norm = float(beam_diameter_ratio)  # because plate radius in norm is 1, beam radius is ratio
    m_beam = (rr_norm <= R_beam_norm).float()

    wv_mm = float(wv_nm) * 1e-6
    opd_mm = (wv_mm / (2.0 * math.pi)) * phi_beam  # mm
    opd_um = (opd_mm * 1000.0)  # um

    if not show_piston:
        sel = m_beam > 0.5
        if sel.any():
            opd_um = opd_um - opd_um[sel].mean()

    # resample OPD to a cartesian disk in um for plotly
    R_plate = float(plate_radius_um)
    R_beam = float(beam_diameter_ratio) * R_plate

    x = np.linspace(-R_plate, R_plate, int(grid))
    y = np.linspace(-R_plate, R_plate, int(grid))
    X, Y = np.meshgrid(x, y, indexing="xy")
    RR = np.sqrt(X**2 + Y**2)
    mask = RR <= R_beam

    opd_np = opd_um.detach().cpu().numpy().astype(np.float32)

    # nearest sample from opd_np using normalized coords mapped to [-1,1] in plate disk
    ix = np.clip(((X / R_plate + 1) * 0.5 * (N - 1)).round().astype(int), 0, N - 1)
    iy = np.clip(((Y / R_plate + 1) * 0.5 * (N - 1)).round().astype(int), 0, N - 1)
    OPD_um_grid = opd_np[iy, ix]

    Z = float(z_plane_um) + float(wavefront_exag) * OPD_um_grid

    X2 = np.where(mask, X, np.nan)
    Y2 = np.where(mask, Y, np.nan)
    Z2 = np.where(mask, Z, np.nan)
    return X2, Y2, Z2
def make_supergaussian_wavefront_cap_and_side_um(
    R_beam_um: float,
    z_peak_um: float = 25.0,
    edge_drop_um: float = 10.0,
    side_len_um: float = 10.0,
    order_m: float = 8.0,
    grid_xy: int = 170,
    Nt: int = 260,
    Nz: int = 60,
):
    """
    Wavefront schematic:
      - A super-Gaussian cap surface (peak at r=0, lower near edge)
      - A cylindrical sidewall attached at r=R_beam
      - sidewall length = side_len_um
      - no bottom surface

    Geometry design (smooth + controllable):
      cap: Z(r) = z_peak - drop*(1 - exp(-(r/R)^ (2m)))
      choose drop so that Z(R) = z_peak - edge_drop

      drop = edge_drop / (1 - exp(-1))
    """
    R = float(R_beam_um)
    z_peak = float(z_peak_um)
    edge_drop = float(edge_drop_um)
    side_len = float(side_len_um)
    m = float(order_m)

    # enforce Z(R)=z_peak-edge_drop
    drop = edge_drop / max(1e-9, (1.0 - math.exp(-1.0)))
    z_edge = z_peak - edge_drop  # cap height at r=R

    # ---- Cap surface on Cartesian grid ----
    x = np.linspace(-R, R, int(grid_xy))
    y = np.linspace(-R, R, int(grid_xy))
    X, Y = np.meshgrid(x, y, indexing="xy")
    RR = np.sqrt(X**2 + Y**2)
    mask = RR <= R

    # super-Gaussian profile
    A = np.exp(- (RR / max(1e-9, R)) ** (2.0 * m))
    Zcap = z_peak - drop * (1.0 - A)

    # NaN outside
    Xcap = np.where(mask, X, np.nan).astype(np.float32)
    Ycap = np.where(mask, Y, np.nan).astype(np.float32)
    Zcap = np.where(mask, Zcap, np.nan).astype(np.float32)

    # ---- Cylindrical sidewall (no bottom) ----
    th = np.linspace(0, 2*np.pi, int(Nt), endpoint=False)
    x_ring = R * np.cos(th)
    y_ring = R * np.sin(th)

    k = np.linspace(0.0, 1.0, int(Nz))[:, None]
    # sidewall goes downward by side_len from z_edge (attached to cap edge)
    Zside = (1.0 - k) * z_edge + k * (z_edge - side_len)

    Xside = np.repeat(x_ring[None, :], int(Nz), axis=0).astype(np.float32)
    Yside = np.repeat(y_ring[None, :], int(Nz), axis=0).astype(np.float32)
    Zside = Zside.astype(np.float32)

    return (Xcap, Ycap, Zcap), (Xside, Yside, Zside)

def build_plotly_figure_um(
    plate_top, plate_bot, plate_side,
    wave_cap, wave_side,
    z_range_um,
    plate_radius_um: float,
    camera_eye=(1.35, 1.25, 0.75),
):
    (Xtop, Ytop, Ztop) = plate_top
    (Xbot, Ybot, Zbot) = plate_bot
    (Xside, Yside, Zside) = plate_side

    (Xcap, Ycap, Zcap) = wave_cap
    (Xwside, Ywside, Zwside) = wave_side

    R = float(plate_radius_um)
    z0, z1 = float(z_range_um[0]), float(z_range_um[1])

    fig = go.Figure()

    # ---- Plate (top now semi-transparent like others) ----
    fig.add_trace(go.Surface(
        x=Xtop, y=Ytop, z=Ztop,
        colorscale="Viridis",
        opacity=0.55,          # was 1.0, now semi-transparent
        showscale=False,
        name="Plate Top",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Surface(
        x=Xbot, y=Ybot, z=Zbot,
        colorscale="Greys",
        opacity=0.55,
        showscale=False,
        name="Plate Bottom",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Surface(
        x=Xside, y=Yside, z=Zside,
        colorscale="Greys",
        opacity=0.45,
        showscale=False,
        name="Plate Sidewall",
        hoverinfo="skip",
    ))

    # ---- Wavefront: Super-Gaussian cap + cylindrical sidewall (no bottom) ----
    fig.add_trace(go.Surface(
        x=Xcap, y=Ycap, z=Zcap,
        colorscale="Blues",
        opacity=0.25,
        showscale=False,
        name="Wavefront cap (Super-Gaussian)",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Surface(
        x=Xwside, y=Ywside, z=Zwside,
        colorscale="Blues",
        opacity=0.18,
        showscale=False,
        name="Wavefront sidewall (10 µm)",
        hoverinfo="skip",
    ))

    # ---- Equal scale on x/y/z to avoid distortion ----
    fig.update_layout(
        scene=dict(
            xaxis_title="X (µm) [schematic]",
            yaxis_title="Y (µm) [schematic]",
            zaxis_title="Z (µm) [schematic]",
            xaxis=dict(range=[-R, R]),
            yaxis=dict(range=[-R, R]),
            zaxis=dict(range=[z0, z1]),
            aspectmode="cube",   # key: same scale on x/y/z
            camera=dict(eye=dict(x=float(camera_eye[0]), y=float(camera_eye[1]), z=float(camera_eye[2]))),
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


# =========================
# Streamlit UI
# =========================
st.set_page_config(layout="wide")
st.title("Phase Plate Simulator | PSF (physical) + 3D (schematic, radius=40µm)")

META_PATH = "run_meta.json"
H_PATH = "h_product.csv"

meta = load_meta(META_PATH)
h0_nm = load_height_nm(H_PATH)

device = "cuda" if torch.cuda.is_available() else "cpu"
st.caption(f"Compute device: {device}")

# Physical plate diameter (mm) used ONLY for PSF physics
diameter_mm = float(meta.get("diameter_mm", 20.0))

# 3D schematic constants (per your request)
VIZ_PLATE_RADIUS_UM = 40.0
Z_BOTTOM_UM = 30.0
Z_WAVE_UM   = 25.0
Z_TOTAL_UM  = 80.0
Z_RANGE_UM  = (0.0, Z_TOTAL_UM)

with st.sidebar:
    st.header("Wavelength (PSF physical + Wavefront phase)")
    wv_nm = st.selectbox("wave_length (nm)", [515.0, 639.0], index=1)

    st.header("PSF (physical)")
    NA = st.slider("NA", 0.02, 0.95, 0.20, 0.01)
    crop_half_um = st.slider("PSF half-window (µm)", 0.5, 50.0, 5.0, 0.5)
    pad_factor = st.slider("pad_factor", 2, 8, 5, 1)
    super_up = st.slider("super_up (FFT count ~ up²)", 1, 6, 4, 1)
    gamma = st.slider("PSF display gamma (no log)", 0.05, 1.0, 0.25, 0.05)

    st.header("Pose (physical for PSF; mapped for 3D)")
    dec_x = st.slider("decenter_x (mm)", -2.0, 2.0, 0.8, 0.01)
    dec_y = st.slider("decenter_y (mm)", -2.0, 2.0, -0.4, 0.01)
    tilt_x = st.slider("tilt_x (deg)", -30.0, 30.0, 15.0, 0.1)
    tilt_y = st.slider("tilt_y (deg)", -30.0, 30.0, 2.0, 0.1)

    st.header("Thickness (physical for phase)")
    substrate_thickness_um = st.slider("substrate_thickness (µm)", 1.0, 200.0, 20.0, 1.0)
    height_bias_um = st.slider("height_bias (µm)  [h_product + bias]", 0.0, 50.0, 10.0, 0.5)

    st.header("Incident beam (physical amplitude)")
    sg_order = st.slider("Super-Gaussian order m", 1.0, 30.0, 10.0, 0.5)
    hard_clip = st.checkbox("Hard clip beam at radius", True)

    st.header("3D (schematic)")
    N_vis = st.selectbox("N_vis (phase map for 3D)", [96, 128, 160, 192, 256], index=1)
    disk_grid = st.slider("3D surface grid", 120, 280, 190, 10)
    relief_exag = st.slider("Relief exaggeration × (visual only)", 0.5, 8.0, 1.0, 0.1)
    wavefront_exag = st.slider("Wavefront OPD exaggeration × (visual only)", 50.0, 2000.0, 400.0, 25.0)
    show_piston = st.checkbox("Show piston in wavefront", True)
    beam_z_span_um = st.slider("Super-Gaussian z-span (µm) [longer]", 5.0, 80.0, 45.0, 1.0)
    beam_wz_um = st.slider("Super-Gaussian axial scale wz (µm)", 0.5, 30.0, 10.0, 0.5)
    aspect_z = st.slider("3D z visual aspect", 0.05, 2.0, 0.45, 0.05)

    st.header("Performance")
    N_psf = st.selectbox("N_psf (pupil grid)", [512, 768, 1024, 1536], index=2)

    autoupdate = st.checkbox("Auto update", True)
    run_btn = st.button("Update now")

do_run = autoupdate or run_btn
if not do_run:
    st.info("Auto-update is off. Adjust sliders and click 'Update now'.")
    st.stop()

# ---- wavelength-dependent n ----
n = get_n_from_meta(meta, float(wv_nm))
h2pi_nm = h2pi_nm_from_n(float(wv_nm), n, 1.0)

cA, cB, cC, cD = st.columns([1, 1, 1, 1])
with cA: st.metric("n(λ)", f"{n:.9f}")
with cB: st.metric("h_2pi(λ)=λ/(n-1) [nm]", f"{h2pi_nm:.2f}")
with cC: st.metric("Physical plate D [mm] (PSF)", f"{diameter_mm:.3f}")
with cD: st.metric("PSF FFT cost", f"{int(super_up)**2} FFTs / update")

st.caption(
    "PSF uses physical parameters; 3D is schematic only (plate radius fixed to 40 µm). "
    "Wavefront disk diameter = plate radius (=> beam diameter = plate diameter/2). "
    "This prevents large-tilt geometry from blowing up the z-axis window."
)

# Prepare tensors
h_psf = upsample_nearest(h0_nm, int(N_psf), device=device)
h_vis = upsample_nearest(h0_nm, int(N_vis), device=device)

# =========================
# PSF (PHYSICAL)
# =========================
t_beam_psf_nm, _, _ = build_beam_domain_thickness_nm(
    h_relief_nm=h_psf,
    diameter_mm=diameter_mm,
    decenter_mm=(dec_x, dec_y),
    tilt_deg=(tilt_x, tilt_y),
    substrate_thickness_um=substrate_thickness_um,
    height_bias_um=height_bias_um,
)
phi_beam_psf = phase_from_thickness_nm(t_beam_psf_nm, float(wv_nm), n, 1.0)

A, xx_mm, yy_mm, dx_pupil_mm, _ = make_supergaussian_amp_mm(
    N=int(N_psf),
    diameter_mm=diameter_mm,
    device=device,
    beam_diameter_ratio=0.5,
    order_m=float(sg_order),
    hard_clip=bool(hard_clip),
)
U = A * torch.exp(1j * phi_beam_psf)

with st.spinner("Computing PSF (physical, supersampling FFTs)…"):
    psf, coord_um, psf_info = psf_supersample_patch(
        U=U,
        xx_mm=xx_mm,
        yy_mm=yy_mm,
        dx_pupil_mm=float(dx_pupil_mm),
        wv_nm=float(wv_nm),
        NA=float(NA),
        pad_factor=int(pad_factor),
        up=int(super_up),
        crop_half_width_um=float(crop_half_um),
    )

psf_norm = psf / (psf.max() + 1e-12)
psf_disp = (psf_norm ** float(gamma)).detach().cpu().numpy()
extent = [coord_um[0].item(), coord_um[-1].item(), coord_um[0].item(), coord_um[-1].item()]

# =========================
# 3D (SCHEMATIC)
# =========================
# Map physical decenter (mm) to schematic decenter (um) proportionally to radius
R_real_um = (diameter_mm / 2.0) * 1000.0
scale_xy = VIZ_PLATE_RADIUS_UM / max(1e-9, R_real_um)
dec_x_um = float(dec_x) * 1000.0 * scale_xy
dec_y_um = float(dec_y) * 1000.0 * scale_xy

# Plate surfaces in um
X0, Y0, Ztop0, Zbot0 = make_disk_surfaces_cartesian_um(
    h_relief_nm=h_vis,
    plate_radius_um=VIZ_PLATE_RADIUS_UM,
    z_bottom_um=Z_BOTTOM_UM,
    substrate_thickness_um=substrate_thickness_um,
    height_bias_um=height_bias_um,
    grid=int(disk_grid),
    relief_exag=float(relief_exag),
)
Xside0, Yside0, Zside0 = make_sidewall_from_boundary_um(
    h_relief_nm=h_vis,
    plate_radius_um=VIZ_PLATE_RADIUS_UM,
    z_bottom_um=Z_BOTTOM_UM,
    substrate_thickness_um=substrate_thickness_um,
    height_bias_um=height_bias_um,
    Nz=60,
    Nt=260,
    relief_exag=float(relief_exag),
)

# Rigid rotation about bottom-center pivot (in um)
Rmat = rotation_matrix_xyz_np(tx_deg=float(tilt_x), ty_deg=float(tilt_y), tz_deg=0.0)
pivot_um = (0.0, 0.0, float(Z_BOTTOM_UM))

Xtop_r, Ytop_r, Ztop_r = apply_R_about_pivot_np(X0, Y0, Ztop0, Rmat, pivot_um)
Xbot_r, Ybot_r, Zbot_r = apply_R_about_pivot_np(X0, Y0, Zbot0, Rmat, pivot_um)
Xside_r, Yside_r, Zside_r = apply_R_about_pivot_np(Xside0, Yside0, Zside0, Rmat, pivot_um)

# translation (schematic)
Xtop_r += dec_x_um; Ytop_r += dec_y_um
Xbot_r += dec_x_um; Ybot_r += dec_y_um
Xside_r += dec_x_um; Yside_r += dec_y_um

plate_top = (Xtop_r, Ytop_r, Ztop_r)
plate_bot = (Xbot_r, Ybot_r, Zbot_r)
plate_side = (Xside_r, Yside_r, Zside_r)

# Wavefront phase (linked to the same PHYSICAL pose), displayed schematically
t_beam_vis_nm, _, _ = build_beam_domain_thickness_nm(
    h_relief_nm=h_vis,
    diameter_mm=diameter_mm,
    decenter_mm=(dec_x, dec_y),
    tilt_deg=(tilt_x, tilt_y),
    substrate_thickness_um=substrate_thickness_um,
    height_bias_um=height_bias_um,
)
phi_beam_vis = phase_from_thickness_nm(t_beam_vis_nm, float(wv_nm), n, 1.0)

# Wavefront disk:
# "wavefront diameter = plate radius" => beam diameter = plate diameter/2 => ratio=0.5
Xw, Yw, Zw = make_wavefront_disk_surface_from_phase_um(
    phi_beam=phi_beam_vis,
    plate_radius_um=VIZ_PLATE_RADIUS_UM,
    z_plane_um=Z_WAVE_UM,
    wv_nm=float(wv_nm),
    beam_diameter_ratio=0.5,
    grid=150,
    wavefront_exag=float(wavefront_exag),
    show_piston=bool(show_piston),
)
wave_disk = (Xw, Yw, Zw)

# === 3D schematic wavefront ===
# beam radius = plate_radius * 0.5 (since beam diameter = plate diameter/2)
beam_radius_um = VIZ_PLATE_RADIUS_UM * 0.5

wave_cap, wave_side = make_supergaussian_wavefront_cap_and_side_um(
    R_beam_um=beam_radius_um,
    z_peak_um=Z_WAVE_UM,       # peak at 25um
    edge_drop_um=10.0,         # edge is 10um lower than peak
    side_len_um=10.0,          # cylinder sidewall length 10um
    order_m=float(sg_order),   # reuse your sg_order slider
    grid_xy=170,
    Nt=260,
    Nz=60,
)

fig3d = build_plotly_figure_um(
    plate_top=plate_top,
    plate_bot=plate_bot,
    plate_side=plate_side,
    wave_cap=wave_cap,
    wave_side=wave_side,
    z_range_um=Z_RANGE_UM,
    plate_radius_um=VIZ_PLATE_RADIUS_UM,
    camera_eye=(1.35, 1.25, 0.75),
)


# =========================
# Layout
# =========================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("PSF (physical, linked to pose + wavelength)")
    fig = plt.figure(figsize=(6, 6))
    plt.imshow(psf_disp, cmap="hot", extent=extent, interpolation="nearest")
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title(
        f"λ={float(wv_nm):.0f}nm | NA={float(NA):.2f} | dx_hi={psf_info['dx_hi_um']:.4f}µm/pix | pad={int(pad_factor)} | up={int(super_up)}"
    )
    plt.colorbar()
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    st.write(
        f"Derived f ≈ {psf_info['f_mm']:.3f} mm; "
        f"dx_base={psf_info['dx_base_um']:.4f} µm/pix; "
        f"dx_hi={psf_info['dx_hi_um']:.4f} µm/pix; "
        f"Npad={psf_info['Npad']}"
    )

with col2:
    st.subheader("3D schematic (plate radius=40µm) + long Super-Gaussian volume")
    st.plotly_chart(fig3d, use_container_width=True)

# =========================
# Sanity checks
# =========================
st.divider()
st.subheader("Sanity checks")

h_min = float(np.min(h0_nm))
h_max = float(np.max(h0_nm))
unique_steps = int(np.unique(h0_nm).size)
st.write(f"- h_product.csv range: {h_min:.1f} nm to {h_max:.1f} nm (≈ {h_max*1e-3:.3f} µm), unique steps: {unique_steps}")

def circular_variance(phi: torch.Tensor, mask: torch.Tensor) -> float:
    sel = mask > 0.5
    z = torch.exp(1j * phi)[sel]
    m = z.mean()
    return float(1.0 - torch.abs(m))

# nominal (no pose) on original resolution to validate wavelength dependence
h0_t = torch.from_numpy(h0_nm).to(device)
m0, _, _, _ = disk_mask_mm(h0_t.shape[0], diameter_mm, device=device)
base_nm_nom = (float(substrate_thickness_um) + float(height_bias_um)) * 1000.0
t_nom = (h0_t + base_nm_nom) * m0

n639 = get_n_from_meta(meta, 639.0)
n515 = get_n_from_meta(meta, 515.0)
phi639_nom = phase_from_thickness_nm(t_nom, 639.0, n639, 1.0)
phi515_nom = phase_from_thickness_nm(t_nom, 515.0, n515, 1.0)

cv_515 = circular_variance(phi515_nom, m0)
cv_639 = circular_variance(phi639_nom, m0)

c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
with c1: st.metric("Circular variance (515nm)", f"{cv_515:.4f}")
with c2: st.metric("Circular variance (639nm)", f"{cv_639:.4f}")
with c3: st.metric("h2pi(515) [nm]", f"{h2pi_nm_from_n(515.0, n515):.2f}")
with c4: st.metric("h2pi(639) [nm]", f"{h2pi_nm_from_n(639.0, n639):.2f}")

st.caption(
    "PSF is physical. 3D is schematic: radius fixed at 40 µm to keep tilt and thickness visible within 0..80 µm z-range. "
    "Wavefront disk diameter = plate radius (beam diameter = plate diameter/2). "
    "If you want wavefront diameter = plate diameter instead, set beam_diameter_ratio to 1.0 in make_wavefront_disk_surface_from_phase_um()."
)

# streamlit run browser_view_psf.py