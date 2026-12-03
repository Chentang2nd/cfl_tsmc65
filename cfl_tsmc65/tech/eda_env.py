"""EDA environment discovery and headless Cadence/Calibre subprocess env builder."""

from __future__ import annotations

import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

PDK_ROOT = Path(
    "/usr/local/share/pdk/tsmc65/"
    "TSMC_65nm_Mixed_Signal_CMOS_PDK/PDK_CRN65LP_v1.7a_Official_IC61_20120914_all"
)
TECH_STACK = "1p6m_4X1Z0U"
CDS_ROOT = Path("/opt/cadence/IC618")
VIRTUOSO_BIN = CDS_ROOT / "bin" / "virtuoso"
STRMOUT_BIN = CDS_ROOT / "bin" / "strmout"
CALIBRE_HOME = Path("/opt/mentor/Calibre2023/aoj_cal_2023.2_16.9")
CALIBRE_BIN = CALIBRE_HOME / "pkgs" / "icv.aoj" / "bin" / "calibre"

CDS_LIC_FILE = CDS_ROOT / "share" / "license" / "license.dat"
MGLS_LIC_FILE = Path("/opt/mentor/license/license.dat")


def get_pdk_root() -> Path:
    """Return the configured TSMC 65nm PDK root path."""
    override = os.environ.get("TSMC65_PDK") or os.environ.get("PDK_HOME")
    return Path(override) if override else PDK_ROOT


def _probe_live_virtuoso_env() -> Optional[Dict[str, str]]:
    """Inherit environment from a live virtuoso process if one exists."""
    try:
        out = subprocess.check_output(["pgrep", "-x", "virtuoso"], text=True).strip()
    except Exception:
        return None
    for pid in out.split():
        try:
            raw = Path("/proc", pid, "environ").read_bytes().decode("utf-8", errors="ignore")
            env = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
            if env.get("CDS_LIC_FILE"):
                return env
        except OSError:
            continue
    return None


def get_eda_env(for_cadence: bool = True) -> Dict[str, str]:
    """Construct clean subprocess environment for headless Virtuoso/strmout/Calibre."""
    live = _probe_live_virtuoso_env()
    env = dict(live) if live is not None else dict(os.environ)

    # Mandatory Cadence IC618 variables (supports local uncounted license.dat)
    env["CADHOME"] = "/opt/cadence"
    env["CDS"] = str(CDS_ROOT)
    env["CDSHOME"] = str(CDS_ROOT)
    env["CADENCE_DIR"] = str(CDS_ROOT)
    env["CDS_INST_DIR"] = str(CDS_ROOT)
    env["CDS_ROOT"] = str(CDS_ROOT)
    env["CDSROOT"] = str(CDS_ROOT)
    env["CDSDIR"] = str(CDS_ROOT)
    env.setdefault("CDS_LIC_FILE", str(CDS_LIC_FILE))
    if not Path(env["CDS_LIC_FILE"]).exists() and CDS_LIC_FILE.exists():
        env["CDS_LIC_FILE"] = str(CDS_LIC_FILE)
    env["CDS_LIC_ONLY"] = "1"
    env["CDS_AUTO_64BIT"] = "ALL"
    env["OA_UNSUPPORTED_PLAT"] = "linux_rhel50_gcc48x"
    env["W3264_NO_HOST_CHECK"] = "1"

    # Strip proxy variables so local IPC and internal tools never route through stale local proxies
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)

    # Mentor / Siemens Calibre variables
    env["CALIBRE_HOME"] = str(CALIBRE_HOME)
    if for_cadence:
        env["LM_LICENSE_FILE"] = env["CDS_LIC_FILE"]
        # Remove external LD_LIBRARY_PATH pollution that breaks IC618 / strmout
        env.pop("LD_LIBRARY_PATH", None)
    else:
        if MGLS_LIC_FILE.exists():
            env["MGLS_LICENSE_FILE"] = str(MGLS_LIC_FILE)
            env["SALT_LICENSE_SERVER"] = str(MGLS_LIC_FILE)
            env["LM_LICENSE_FILE"] = f"{env['CDS_LIC_FILE']}:{MGLS_LIC_FILE}"

    path_parts = [
        str(CDS_ROOT / "tools" / "bin"),
        str(CDS_ROOT / "tools" / "dfII" / "bin"),
        str(CALIBRE_HOME / "bin"),
        env.get("PATH", ""),
    ]
    env["PATH"] = ":".join(p for p in path_parts if p)
    return env


def prepare_cadence_runtime(env: Dict[str, str]) -> None:
    """Apply WSL2-safe file descriptor limit and ensure cdsNameServer is running (avoids 288s SYN hang on :7325)."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(4096, hard) if hard > 0 else 4096
        if soft > target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, target))
    except (ValueError, OSError):
        pass

    cds_ns = CDS_ROOT / "tools.lnx86" / "bin" / "cdsNameServer"
    if cds_ns.exists():
        try:
            chk = subprocess.run(["pgrep", "-x", "cdsNameServer"], capture_output=True)
            if chk.returncode != 0:
                subprocess.Popen(
                    [str(cds_ns)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(0.5)
        except Exception:
            pass


def has_virtuoso() -> bool:
    """Return True if headless Virtuoso, strmout, PDK, and license exist."""
    return (
        VIRTUOSO_BIN.exists()
        and STRMOUT_BIN.exists()
        and CDS_LIC_FILE.exists()
        and get_pdk_root().exists()
    )


def has_calibre() -> bool:
    """Return True if Calibre executable, license, and PDK decks exist."""
    return (
        CALIBRE_BIN.exists()
        and MGLS_LIC_FILE.exists()
        and get_pdk_root().exists()
    )


def get_calibre_deck_paths() -> Dict[str, Path]:
    """Return authoritative 1p6m_4X1Z0U DRC/LVS/RCX deck and layermap paths."""
    pdk = get_pdk_root()
    calibre_online = pdk / "Calibre" / "online"
    return {
        "drc": calibre_online / "drc_online" / TECH_STACK / "calibre.drc",
        "lvs": calibre_online / "lvs_online" / TECH_STACK / "calibre.lvs",
        "rcx": calibre_online / "rcx_online" / TECH_STACK / "calibre.rcx",
        "layermap": pdk / "Techfile" / "online" / TECH_STACK / "techfile_lib" / "tsmcN65" / "tsmcN65.layermap",
        "tech_lib": pdk / "Techfile" / "online" / TECH_STACK / "techfile_lib" / "tsmcN65",
        "tsmc_lib": pdk / "tsmcN65",
    }
