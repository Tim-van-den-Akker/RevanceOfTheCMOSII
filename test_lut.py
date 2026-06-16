"""
MOSFET LUT demo — design-oriented plots and gm/Id sizing.

Run with:
    uv run python benchmarks/test_lut.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
from sedes import SimulationPool, LutConfig


# ngspice cannot tokenise paths containing spaces (it splits on whitespace
# even inside quotes). The source PDK lives under "/Library/Application
# Support/..." and uses nested `.lib` indirections that don't propagate
# their `.param` scope cleanly into ngspice. Flatten it once into a tmp
# file that splices the TT corner params directly into the MOS model
# section, so a plain `.include` works.
def _materialise_pdk() -> str:
    src = Path("/Library/Application Support/LTspice/logic018 no1of copy.l")
    dst_dir = Path("/tmp/sedes_pdk")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "logic018_no1of_TT_flat.l"

    lines = src.read_text().splitlines()

    def section(start_tag: str, end_tag: str) -> list[str]:
        out, inside = [], False
        for ln in lines:
            stripped = ln.strip().upper()
            if stripped == start_tag.upper():
                inside = True
                continue
            if inside and stripped == end_tag.upper():
                break
            if inside:
                out.append(ln)
        return out

    tt_lines = [ln for ln in section(".LIB TT", ".ENDL TT")
                if not ln.lstrip().lower().startswith(".lib ")]
    mos_lines = [ln for ln in section(".LIB MOS", ".ENDL MOS")
                 if not ln.lstrip().lower().startswith(".lib ")]

    # The Mac variant of this PDK omits cjswgn/cjswgp; the LTspice
    # schematic supplies them via an explicit `.params` line. Inject them
    # here so the model card resolves.
    dst.write_text(
        "* flattened TT corner of logic018 no1of (tmp build)\n"
        ".param cjswgn = 0 cjswgp = 0\n"
        + "\n".join(tt_lines) + "\n"
        + "\n".join(mos_lines) + "\n"
    )
    return str(dst)


PDK_FILE = _materialise_pdk()

pool = SimulationPool(workers=8)

# ─────────────────────────────────────────────────────────────────────────────
# Generate 3-D LUT: 4 L values × 37 Vgs × 37 Vds
# ─────────────────────────────────────────────────────────────────────────────

cfg = LutConfig(
    device_type="nmos",
    model_file=PDK_FILE,
    model_name="nch",
    lengths=(200e-9, 2000e-9, 100e-9),   # 200 nm → 2 µm in 100 nm steps
    vgs=(0.0, 1.8, 0.005),
    vds=(0.0, 1.8, 0.005),
    op_params=["cgs", "cgd"]
)

print(f"Generating LUT: {cfg}")
lut = pool.generate_lut(cfg)
print(f"LUT shape: {lut.id.shape}  (n_l={len(lut.lengths)}, n_vgs, n_vds)")
print("amount of points:", lut.id.size)

# ─────────────────────────────────────────────────────────────────────────────
# Design-oriented plots (no Vgs/Vds axes)
# ─────────────────────────────────────────────────────────────────────────────

print("\nGenerating design plots ...")
fig = lut.plot()
fig.suptitle("180NM NMOS  (200–2000 nm)", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()

# ─────────────────────────────────────────────────────────────────────────────
# gm/Id transistor sizing
# ─────────────────────────────────────────────────────────────────────────────

result = lut.design(gm_id=20.0, gain=200.0, ids=20e-6)
print(result)
print(f"  W       = {result.w*1e6:.2f} µm")
print(f"  L       = {result.l*1e9:.0f} nm")
print(f"  Vgs     = {result.vgs:.3f} V")
print(f"  Vds     = {result.vds:.3f} V")
print(f"  Id      = {result.id*1e6:.1f} µA")
print(f"  gm/Id   = {result.gm_over_id:.2f} V⁻¹")
print(f"  Gain    = {result.gain:.1f} V/V")
print("  Constraint errors:")
for name, err in result.constraint_errors:
    print(f"    {name}: {err*100:+.1f}%")

plt.show()
