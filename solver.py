"""
Mesin perhitungan analisis struktur 2D (Direct Stiffness Method)
dan evaluasi kapasitas beton bertulang berdasarkan SNI 2847.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
import re
import sqlite3
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import numpy as np
import pandas as pd
import requests


LOAD_COMBINATIONS: dict[str, dict[str, float]] = {
    "1.2D + 1.6L": {"DEAD": 1.2, "LIVE": 1.6},
    "1.4D": {"DEAD": 1.4, "LIVE": 0.0},
    "1.0D + 1.0L (Service)": {"DEAD": 1.0, "LIVE": 1.0},
}

SUPPORT_ALIASES: dict[str, str] = {
    "FREE": "FREE",
    "NONE": "FREE",
    "BEBAS": "FREE",
    "NAN": "FREE",
    "": "FREE",
    "PIN": "SENDI",
    "HINGE": "SENDI",
    "SENDI": "SENDI",
    "ROLLER": "ROLL",
    "ROLL": "ROLL",
    "ROL": "ROLL",
    "FIXED": "JEPIT",
    "CLAMPED": "JEPIT",
    "JEPIT": "JEPIT",
}

GAMMA_CONCRETE_KN_M3 = 24.0


@dataclass
class NodeData:
    """Representasi titik simpul (node) struktur 2D."""

    node_id: str
    x: float
    y: float
    support: str = "FREE"

    @property
    def restraints(self) -> tuple[bool, bool, bool]:
        """Mengembalikan status kekangan DOF (ux, uy, rz)."""
        sup = normalize_support(self.support)
        if sup == "JEPIT":
            return (True, True, True)
        if sup == "SENDI":
            return (True, True, False)
        if sup == "ROLL":
            return (False, True, False)
        return (False, False, False)


@dataclass
class MaterialData:
    """Properti material beton dan baja tulangan."""

    mat_id: str
    fc: float  # MPa
    fy: float  # MPa
    e_mpa: float | None = None
    gamma: float = GAMMA_CONCRETE_KN_M3

    @property
    def elastic_modulus_mpa(self) -> float:
        if self.e_mpa is not None and self.e_mpa > 0:
            return float(self.e_mpa)
        return 4700.0 * math.sqrt(max(self.fc, 1.0))

    @property
    def elastic_modulus_kn_m2(self) -> float:
        return self.elastic_modulus_mpa * 1000.0


@dataclass
class SectionData:
    """Properti penampang elemen beton bertulang."""

    sec_id: str
    b_mm: float
    h_mm: float
    rho: float = 0.01
    cover_mm: float = 50.0
    av_s_mm2_per_mm: float | None = None

    @property
    def area_m2(self) -> float:
        return (self.b_mm / 1000.0) * (self.h_mm / 1000.0)

    @property
    def inertia_m4(self) -> float:
        b_m = self.b_mm / 1000.0
        h_m = self.h_mm / 1000.0
        return (b_m * (h_m ** 3)) / 12.0


@dataclass
class ElementData:
    """Definisi elemen rangka 2D antara dua node."""

    elem_id: str
    node_i: str
    node_j: str
    mat_id: str
    sec_id: str
    role: str = "Member"


@dataclass
class LoadData:
    """Definisi beban pada elemen atau titik simpul."""

    load_id: str
    target_id: str
    load_type: str  # UDL, POINT, NODAL_FX, NODAL_FY, NODAL_MZ
    load_case: str  # DEAD, LIVE
    value: float
    position: float | None = None  # Jarak dari node_i (m) untuk beban POINT
    direction: str = "GLOBAL_Y"


@dataclass
class ElementResult:
    """Hasil gaya dalam 25 titik, deformasi, dan cek SNI 2847 per elemen."""

    elem_id: str
    node_i: str
    node_j: str
    role: str
    x_i: float
    y_i: float
    x_j: float
    y_j: float
    length_m: float
    cos_a: float
    sin_a: float
    b_mm: float
    h_mm: float
    fc_mpa: float
    fy_mpa: float
    stations_df: pd.DataFrame
    end_forces_local: np.ndarray
    applied_udl_wy: float
    applied_point_loads: list[tuple[float, float]]
    n_max_kn: float
    n_min_kn: float
    v_max_kn: float
    v_min_kn: float
    m_max_knm: float
    m_min_knm: float
    mu_knm: float
    vu_kn: float
    nu_kn: float
    phi_mn_knm: float
    phi_vn_kn: float
    dcr_flexure: float
    dcr_shear: float
    delta_max_mm: float
    delta_allow_mm: float
    status: str


@dataclass
class AnalysisResult:
    """Bundel lengkap hasil analisis struktur 2D J-STA."""

    project_name: str
    engineer_name: str
    load_combination: str
    source_mode: str
    nodes: dict[str, NodeData]
    materials: dict[str, MaterialData]
    sections: dict[str, SectionData]
    elements: list[ElementData]
    loads: list[LoadData]
    element_results: list[ElementResult]
    displacements_df: pd.DataFrame
    reactions_df: pd.DataFrame
    sni_df: pd.DataFrame
    internal_summary_df: pd.DataFrame
    all_stations_df: pd.DataFrame
    overall_status: str
    max_dcr_flexure: float
    max_dcr_shear: float
    max_deflection_mm: float
    max_allow_deflection_mm: float
    equilibrium_error: dict[str, float] = field(default_factory=dict)
    raw_tables: dict[str, pd.DataFrame] = field(default_factory=dict)


def normalize_support(support: Any) -> str:
    """Menormalisasi nama tumpuan dari berbagai variasi input."""
    if support is None or (isinstance(support, float) and math.isnan(support)):
        return "FREE"
    key = str(support).strip().upper()
    return SUPPORT_ALIASES.get(key, "FREE")


def normalize_load_case(load_case: Any) -> str:
    """Menormalisasi nama kasus beban (DEAD / LIVE)."""
    if load_case is None or (isinstance(load_case, float) and math.isnan(load_case)):
        return "LIVE"
    key = str(load_case).strip().upper()
    if key in {"D", "DL", "DEAD", "MATI"}:
        return "DEAD"
    if key in {"L", "LL", "LIVE", "HIDUP"}:
        return "LIVE"
    return key


def convert_pubhtml_to_xlsx_url(url: str) -> str:
    """Mengonversi URL Publish-to-the-Web Google Sheets (.pubhtml) menjadi URL unduhan .xlsx."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL Google Sheets tidak boleh kosong.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL Google Sheets harus diawali http:// atau https://.")
    if "docs.google.com" not in parsed.netloc.lower():
        raise ValueError("URL harus berasal dari domain docs.google.com/spreadsheets.")

    path = parsed.path
    query = parse_qs(parsed.query)

    if "/pubhtml" in path:
        new_path = re.sub(r"/pubhtml.*$", "/pub", path)
        new_query = {"output": "xlsx"}
        if "gid" in query and query.get("single", ["false"])[0].lower() == "true":
            # Tetap ambil seluruh workbook agar 5 sheet terbaca; jika hanya 1 gid, output=xlsx tetap mengembalikan workbook.
            pass
        return urlunparse((parsed.scheme, parsed.netloc, new_path, "", urlencode(new_query), ""))

    if path.endswith("/pub"):
        query["output"] = ["xlsx"]
        return urlunparse((parsed.scheme, parsed.netloc, path, "", urlencode(query, doseq=True), ""))

    if "/edit" in path or "/view" in path:
        new_path = re.sub(r"/(edit|view).*$", "/export", path)
        return urlunparse((parsed.scheme, parsed.netloc, new_path, "", urlencode({"format": "xlsx"}), ""))

    if "output=xlsx" in parsed.query or "format=xlsx" in parsed.query:
        return cleaned

    raise ValueError(
        "Format URL tidak dikenali. Gunakan tautan Google Sheets 'Publish to the web' berakhiran .pubhtml."
    )


def _create_sqlite_from_frames(tables: dict[str, pd.DataFrame]) -> sqlite3.Connection:
    """Memuat kamus DataFrame ke database SQLite in-memory sesuai skema 5 tabel wajib."""
    required = ["Nodes", "Materials", "Sections", "Elements", "Loads"]
    conn = sqlite3.connect(":memory:")
    case_map = {k.strip().lower(): k for k in tables.keys()}

    for table_name in required:
        matched_key = case_map.get(table_name.lower())
        if matched_key is None:
            conn.close()
            raise ValueError(
                f"Sheet '{table_name}' tidak ditemukan pada file Excel/Google Sheets. "
                f"Pastikan tersedia 5 sheet: {', '.join(required)}."
            )
        df = tables[matched_key].copy()
        df.columns = [str(c).strip() for c in df.columns]
        df.to_sql(table_name, conn, if_exists="replace", index=False)

    return conn


def load_gsheets_to_sqlite(url: str) -> tuple[sqlite3.Connection, dict[str, pd.DataFrame]]:
    """Mengunduh Google Sheets (.pubhtml -> .xlsx) dan memuat ke SQLite in-memory."""
    xlsx_url = convert_pubhtml_to_xlsx_url(url)
    try:
        resp = requests.get(xlsx_url, timeout=25)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Gagal mengunduh data Google Sheets dari {xlsx_url}: {exc}") from exc

    try:
        sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None, engine="openpyxl")
    except Exception as exc:
        raise ValueError(
            "File yang diunduh bukan workbook Excel (.xlsx) yang valid. "
            "Pastikan spreadsheet sudah di-'Publish to the web' sebagai seluruh dokumen."
        ) from exc

    conn = _create_sqlite_from_frames(sheets)
    normalized_sheets = {
        tbl: pd.read_sql_query(f'SELECT * FROM "{tbl}"', conn)
        for tbl in ["Nodes", "Materials", "Sections", "Elements", "Loads"]
    }
    return conn, normalized_sheets


def build_quick_portal_sqlite(
    span_m: float,
    height_m: float,
    support_left: str,
    support_right: str,
    q_kn_m: float,
    p_kn: float,
    load_case: str,
    b_mm: float,
    h_mm: float,
    fc_mpa: float,
    fy_mpa: float,
    rho: float = 0.01,
    include_self_weight: bool = True,
) -> tuple[sqlite3.Connection, dict[str, pd.DataFrame]]:
    """Membangun model Portal 2D 1-bentang ke dalam SQLite in-memory."""
    nodes_df = pd.DataFrame(
        [
            {"node_id": "N1", "x": 0.0, "y": 0.0, "support": normalize_support(support_left)},
            {"node_id": "N2", "x": 0.0, "y": float(height_m), "support": "FREE"},
            {"node_id": "N3", "x": float(span_m), "y": float(height_m), "support": "FREE"},
            {"node_id": "N4", "x": float(span_m), "y": 0.0, "support": normalize_support(support_right)},
        ]
    )
    materials_df = pd.DataFrame(
        [
            {
                "mat_id": "M1",
                "fc": float(fc_mpa),
                "fy": float(fy_mpa),
                "E": 4700.0 * math.sqrt(max(float(fc_mpa), 1.0)),
                "gamma": GAMMA_CONCRETE_KN_M3,
            }
        ]
    )
    sections_df = pd.DataFrame(
        [
            {
                "sec_id": "S1",
                "b": float(b_mm),
                "h": float(h_mm),
                "rho": float(rho),
                "cover": 50.0,
            }
        ]
    )
    elements_df = pd.DataFrame(
        [
            {"elem_id": "C1", "node_i": "N1", "node_j": "N2", "mat_id": "M1", "sec_id": "S1", "role": "Kolom Kiri"},
            {"elem_id": "B1", "node_i": "N2", "node_j": "N3", "mat_id": "M1", "sec_id": "S1", "role": "Balok"},
            {"elem_id": "C2", "node_i": "N4", "node_j": "N3", "mat_id": "M1", "sec_id": "S1", "role": "Kolom Kanan"},
        ]
    )

    loads_rows: list[dict[str, Any]] = []
    case_norm = normalize_load_case(load_case)
    load_idx = 1

    if include_self_weight:
        sw_kn_m = GAMMA_CONCRETE_KN_M3 * (b_mm / 1000.0) * (h_mm / 1000.0)
        for eid in ("C1", "B1", "C2"):
            loads_rows.append(
                {
                    "load_id": f"L{load_idx}",
                    "target_id": eid,
                    "load_type": "UDL",
                    "load_case": "DEAD",
                    "value": sw_kn_m,
                    "position": None,
                    "direction": "GLOBAL_Y",
                }
            )
            load_idx += 1

    if abs(q_kn_m) > 1e-12:
        loads_rows.append(
            {
                "load_id": f"L{load_idx}",
                "target_id": "B1",
                "load_type": "UDL",
                "load_case": case_norm,
                "value": float(q_kn_m),
                "position": None,
                "direction": "GLOBAL_Y",
            }
        )
        load_idx += 1

    if abs(p_kn) > 1e-12:
        loads_rows.append(
            {
                "load_id": f"L{load_idx}",
                "target_id": "B1",
                "load_type": "POINT",
                "load_case": case_norm,
                "value": float(p_kn),
                "position": float(span_m) / 2.0,
                "direction": "GLOBAL_Y",
            }
        )

    loads_df = pd.DataFrame(
        loads_rows,
        columns=["load_id", "target_id", "load_type", "load_case", "value", "position", "direction"],
    )
    tables = {
        "Nodes": nodes_df,
        "Materials": materials_df,
        "Sections": sections_df,
        "Elements": elements_df,
        "Loads": loads_df,
    }
    conn = _create_sqlite_from_frames(tables)
    return conn, tables


def generate_gsheets_template_xlsx() -> bytes:
    """Menghasilkan file Excel template 5 sheet untuk diimpor lewat Google Sheets."""
    _, tables = build_quick_portal_sqlite(
        span_m=6.0,
        height_m=4.0,
        support_left="Jepit",
        support_right="Jepit",
        q_kn_m=18.0,
        p_kn=25.0,
        load_case="LIVE",
        b_mm=300.0,
        h_mm=500.0,
        fc_mpa=25.0,
        fy_mpa=400.0,
        rho=0.01,
        include_self_weight=True,
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


def _pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True, default: Any = None) -> pd.Series:
    """Mengambil kolom dari DataFrame dengan pencarian nama kolom yang toleran."""
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lookup:
            return df[lookup[cand.lower()]]
    if required:
        raise ValueError(f"Kolom wajib ({' / '.join(candidates)}) tidak ditemukan di tabel.")
    return pd.Series([default] * len(df), index=df.index)


def _read_model_from_sqlite(
    conn: sqlite3.Connection,
) -> tuple[dict[str, NodeData], dict[str, MaterialData], dict[str, SectionData], list[ElementData], list[LoadData]]:
    """Membaca dan memvalidasi 5 tabel dari SQLite in-memory menjadi objek model."""
    nodes_df = pd.read_sql_query('SELECT * FROM "Nodes"', conn).dropna(how="all")
    mats_df = pd.read_sql_query('SELECT * FROM "Materials"', conn).dropna(how="all")
    secs_df = pd.read_sql_query('SELECT * FROM "Sections"', conn).dropna(how="all")
    elems_df = pd.read_sql_query('SELECT * FROM "Elements"', conn).dropna(how="all")
    loads_df = pd.read_sql_query('SELECT * FROM "Loads"', conn).dropna(how="all")

    if nodes_df.empty or elems_df.empty or mats_df.empty or secs_df.empty:
        raise ValueError("Tabel Nodes, Materials, Sections, dan Elements tidak boleh kosong.")

    nodes: dict[str, NodeData] = {}
    n_ids = _pick_col(nodes_df, ["node_id", "id", "node"])
    n_xs = _pick_col(nodes_df, ["x", "coord_x", "x_m"])
    n_ys = _pick_col(nodes_df, ["y", "coord_y", "y_m"])
    n_sups = _pick_col(nodes_df, ["support", "tumpuan", "restraint"], required=False, default="FREE")
    for nid, x, y, sup in zip(n_ids, n_xs, n_ys, n_sups):
        key = str(nid).strip()
        nodes[key] = NodeData(node_id=key, x=float(x), y=float(y), support=normalize_support(sup))

    materials: dict[str, MaterialData] = {}
    m_ids = _pick_col(mats_df, ["mat_id", "id", "material"])
    m_fc = _pick_col(mats_df, ["fc", "fc_mpa", "f'c"])
    m_fy = _pick_col(mats_df, ["fy", "fy_mpa"])
    m_e = _pick_col(mats_df, ["e", "e_mpa", "ec"], required=False, default=None)
    m_g = _pick_col(mats_df, ["gamma", "berat_jenis"], required=False, default=GAMMA_CONCRETE_KN_M3)
    for mid, fc, fy, e_val, g_val in zip(m_ids, m_fc, m_fy, m_e, m_g):
        key = str(mid).strip()
        e_num = None if pd.isna(e_val) else float(e_val)
        g_num = GAMMA_CONCRETE_KN_M3 if pd.isna(g_val) else float(g_val)
        materials[key] = MaterialData(mat_id=key, fc=float(fc), fy=float(fy), e_mpa=e_num, gamma=g_num)

    sections: dict[str, SectionData] = {}
    s_ids = _pick_col(secs_df, ["sec_id", "id", "section"])
    s_b = _pick_col(secs_df, ["b", "b_mm", "width"])
    s_h = _pick_col(secs_df, ["h", "h_mm", "height", "depth"])
    s_rho = _pick_col(secs_df, ["rho", "rasio_tulangan"], required=False, default=0.01)
    s_cov = _pick_col(secs_df, ["cover", "cover_mm", "selimut"], required=False, default=50.0)
    s_avs = _pick_col(secs_df, ["av_s", "av_per_s"], required=False, default=None)
    for sid, b, h, rho_v, cov_v, avs_v in zip(s_ids, s_b, s_h, s_rho, s_cov, s_avs):
        key = str(sid).strip()
        rho_num = 0.01 if pd.isna(rho_v) else float(rho_v)
        if rho_num > 0.15:  # Jika user input persen misalnya 1.2 (%)
            rho_num /= 100.0
        cov_num = 50.0 if pd.isna(cov_v) else float(cov_v)
        avs_num = None if pd.isna(avs_v) else float(avs_v)
        sections[key] = SectionData(
            sec_id=key, b_mm=float(b), h_mm=float(h), rho=rho_num, cover_mm=cov_num, av_s_mm2_per_mm=avs_num
        )

    elements: list[ElementData] = []
    e_ids = _pick_col(elems_df, ["elem_id", "id", "element"])
    e_ni = _pick_col(elems_df, ["node_i", "start_node", "ni"])
    e_nj = _pick_col(elems_df, ["node_j", "end_node", "nj"])
    e_mat = _pick_col(elems_df, ["mat_id", "material", "mat"])
    e_sec = _pick_col(elems_df, ["sec_id", "section", "sec"])
    e_role = _pick_col(elems_df, ["role", "type", "tipe"], required=False, default="Member")
    for eid, ni, nj, mid, sid, role in zip(e_ids, e_ni, e_nj, e_mat, e_sec, e_role):
        eid_s, ni_s, nj_s = str(eid).strip(), str(ni).strip(), str(nj).strip()
        mid_s, sid_s = str(mid).strip(), str(sid).strip()
        if ni_s not in nodes or nj_s not in nodes:
            raise ValueError(f"Elemen {eid_s} merujuk node yang tidak terdaftar ({ni_s}, {nj_s}).")
        if mid_s not in materials:
            raise ValueError(f"Elemen {eid_s} merujuk material '{mid_s}' yang tidak terdaftar.")
        if sid_s not in sections:
            raise ValueError(f"Elemen {eid_s} merujuk penampang '{sid_s}' yang tidak terdaftar.")
        role_s = "Member" if pd.isna(role) else str(role).strip()
        elements.append(ElementData(elem_id=eid_s, node_i=ni_s, node_j=nj_s, mat_id=mid_s, sec_id=sid_s, role=role_s))

    loads: list[LoadData] = []
    if not loads_df.empty:
        l_ids = _pick_col(loads_df, ["load_id", "id"], required=False, default=None)
        l_target = _pick_col(loads_df, ["target_id", "elem_id", "node_id", "target"])
        l_type = _pick_col(loads_df, ["load_type", "type", "jenis"])
        l_case = _pick_col(loads_df, ["load_case", "case", "kasus"], required=False, default="LIVE")
        l_val = _pick_col(loads_df, ["value", "nilai", "magnitude"])
        l_pos = _pick_col(loads_df, ["position", "pos", "x_pos"], required=False, default=None)
        l_dir = _pick_col(loads_df, ["direction", "dir", "arah"], required=False, default="GLOBAL_Y")
        for idx, (lid, tgt, ltype, lcase, val, pos, dirc) in enumerate(
            zip(l_ids, l_target, l_type, l_case, l_val, l_pos, l_dir), start=1
        ):
            lid_s = f"L{idx}" if lid is None or pd.isna(lid) else str(lid).strip()
            pos_val = None if pd.isna(pos) else float(pos)
            dir_s = "GLOBAL_Y" if pd.isna(dirc) else str(dirc).strip().upper()
            loads.append(
                LoadData(
                    load_id=lid_s,
                    target_id=str(tgt).strip(),
                    load_type=str(ltype).strip().upper(),
                    load_case=normalize_load_case(lcase),
                    value=float(val),
                    position=pos_val,
                    direction=dir_s,
                )
            )

    return nodes, materials, sections, elements, loads


def _element_local_stiffness(ea: float, ei: float, length: float) -> np.ndarray:
    """Matriks kekakuan lokal 6x6 elemen frame 2D (ux1, uy1, rz1, ux2, uy2, rz2)."""
    L = length
    L2 = L * L
    L3 = L * L * L
    k1 = ea / L
    k2 = 12.0 * ei / L3
    k3 = 6.0 * ei / L2
    k4 = 4.0 * ei / L
    k5 = 2.0 * ei / L
    return np.array(
        [
            [k1, 0.0, 0.0, -k1, 0.0, 0.0],
            [0.0, k2, k3, 0.0, -k2, k3],
            [0.0, k3, k4, 0.0, -k3, k5],
            [-k1, 0.0, 0.0, k1, 0.0, 0.0],
            [0.0, -k2, -k3, 0.0, k2, -k3],
            [0.0, k3, k5, 0.0, -k3, k4],
        ],
        dtype=float,
    )


def _transformation_matrix(c: float, s: float) -> np.ndarray:
    """Matriks transformasi 6x6 dari koordinat global ke lokal."""
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    T = np.zeros((6, 6), dtype=float)
    T[:3, :3] = R
    T[3:, 3:] = R
    return T


def _project_load_to_local(value: float, direction: str, c: float, s: float) -> tuple[float, float]:
    """Memproyeksikan komponen beban ke sumbu lokal (px_loc, py_loc)."""
    d = direction.upper()
    if d in {"GLOBAL_Y", "GLOBAL_Y_DOWN", "GRAVITY"}:
        gx, gy = 0.0, -value
        return c * gx + s * gy, -s * gx + c * gy
    if d == "GLOBAL_Y_UP":
        gx, gy = 0.0, value
        return c * gx + s * gy, -s * gx + c * gy
    if d == "GLOBAL_X":
        gx, gy = value, 0.0
        return c * gx + s * gy, -s * gx + c * gy
    if d == "LOCAL_Y":
        return 0.0, value
    if d == "LOCAL_X":
        return value, 0.0
    # Default: gravity downward
    gx, gy = 0.0, -value
    return c * gx + s * gy, -s * gx + c * gy


def _fixed_end_equivalent_nodal_local(
    length: float,
    udls: list[tuple[float, float]],
    points: list[tuple[float, float, float]],
) -> np.ndarray:
    """
    Menghitung vektor beban nodal ekuivalen lokal F_eq (gaya yang bekerja pada node oleh beban).
    Reaksi jepit ujung adalah -F_eq.
    """
    L = length
    feq = np.zeros(6, dtype=float)

    for wx, wy in udls:
        feq[0] += 0.5 * wx * L
        feq[3] += 0.5 * wx * L
        feq[1] += 0.5 * wy * L
        feq[2] += wy * (L ** 2) / 12.0
        feq[4] += 0.5 * wy * L
        feq[5] -= wy * (L ** 2) / 12.0

    for px, py, a in points:
        a = max(0.0, min(L, a))
        b = L - a
        feq[0] += px * (b / L)
        feq[3] += px * (a / L)
        feq[1] += py * (b ** 2) * (3.0 * a + b) / (L ** 3)
        feq[2] += py * a * (b ** 2) / (L ** 2)
        feq[4] += py * (a ** 2) * (a + 3.0 * b) / (L ** 3)
        feq[5] -= py * (a ** 2) * b / (L ** 2)

    return feq


def _fixed_fixed_span_deflection(
    x: float,
    length: float,
    ea: float,
    ei: float,
    udls: list[tuple[float, float]],
    points: list[tuple[float, float, float]],
) -> tuple[float, float]:
    """Lendutan aksial & transversal eksak balok terjepit penuh akibat beban antar-node."""
    L = length
    u_ff = 0.0
    v_ff = 0.0

    for wx, wy in udls:
        u_ff += wx * x * (L - x) / (2.0 * ea)
        v_ff += wy * (x ** 2) * ((L - x) ** 2) / (24.0 * ei)

    for px, py, a in points:
        a = max(0.0, min(L, a))
        b = L - a
        if x <= a:
            u_ff += px * b * x / (ea * L)
            v_ff += (py * (b ** 2) * (x ** 2) / (6.0 * ei * (L ** 3))) * (
                3.0 * a * L - (3.0 * a + b) * x
            )
        else:
            xp = L - x
            u_ff += px * a * xp / (ea * L)
            v_ff += (py * (a ** 2) * (xp ** 2) / (6.0 * ei * (L ** 3))) * (
                3.0 * b * L - (3.0 * b + a) * xp
            )

    return u_ff, v_ff


def _evaluate_internal_forces_at_x(
    x: float,
    f_end1_local: np.ndarray,
    udls: list[tuple[float, float]],
    points: list[tuple[float, float, float]],
    include_point_at_x: bool = True,
) -> tuple[float, float, float]:
    """
    Menghitung gaya aksial N(x), geser V(x), dan momen lentur M(x) pada posisi x.
    Konvensi: N > 0 tarik, V > 0 geser positif balok, M > 0 lentur positif (sagging).
    """
    fx1, fy1, fm1 = float(f_end1_local[0]), float(f_end1_local[1]), float(f_end1_local[2])
    wx_tot = sum(wx for wx, _ in udls)
    wy_tot = sum(wy for _, wy in udls)

    n_val = -fx1 - wx_tot * x
    v_val = fy1 + wy_tot * x
    m_val = -fm1 + fy1 * x + 0.5 * wy_tot * (x ** 2)

    tol = 1e-9
    for px, py, a in points:
        hit = (x >= a - tol) if include_point_at_x else (x > a + tol)
        if hit:
            n_val -= px
            v_val += py
        if x > a:
            m_val += py * (x - a)

    return n_val, v_val, m_val


def _check_sni_2847_element(
    sec: SectionData,
    mat: MaterialData,
    length_m: float,
    mu_knm: float,
    vu_kn: float,
    delta_max_mm: float,
) -> tuple[float, float, float, float, float, str]:
    """
    Mengevaluasi kapasitas lentur (phi Mn), geser (phi Vn), DCR, dan batas lendutan SNI 2847.
    """
    b = sec.b_mm
    h = sec.h_mm
    d = max(h - sec.cover_mm, 0.8 * h)
    fc = mat.fc
    fy = mat.fy
    fyt = min(fy, 420.0)

    # Kapasitas lentur SNI 2847 (phi = 0.90)
    as_mm2 = sec.rho * b * d
    a_mm = (as_mm2 * fy) / (0.85 * fc * b)
    a_mm = min(a_mm, 0.85 * d)
    mn_knm = as_mm2 * fy * (d - 0.5 * a_mm) / 1e6
    phi_mn_knm = max(0.90 * mn_knm, 1e-6)

    # Kapasitas geser SNI 2847 (phi = 0.75)
    vc_kn = (0.17 * 1.0 * math.sqrt(fc) * b * d) / 1000.0
    if sec.av_s_mm2_per_mm is not None and sec.av_s_mm2_per_mm >= 0:
        av_s = sec.av_s_mm2_per_mm
    else:
        # Asumsi sengkang standar 2 kaki D10-150 atau minimum SNI
        av_s_default = (2.0 * (math.pi * (10.0 ** 2) / 4.0)) / 150.0
        av_s_min = max(0.062 * math.sqrt(fc) * b / fyt, 0.35 * b / fyt)
        av_s = max(av_s_default, av_s_min)

    vs_raw_kn = (av_s * fyt * d) / 1000.0
    vs_cap_kn = (0.66 * math.sqrt(fc) * b * d) / 1000.0
    vs_kn = min(vs_raw_kn, vs_cap_kn)
    phi_vn_kn = max(0.75 * (vc_kn + vs_kn), 1e-6)

    dcr_flexure = mu_knm / phi_mn_knm
    dcr_shear = vu_kn / phi_vn_kn
    delta_allow_mm = (length_m * 1000.0) / 240.0

    is_safe = (dcr_flexure <= 1.0 + 1e-9) and (dcr_shear <= 1.0 + 1e-9) and (delta_max_mm <= delta_allow_mm + 1e-9)
    status = "AMAN" if is_safe else "TIDAK AMAN"
    return phi_mn_knm, phi_vn_kn, dcr_flexure, dcr_shear, delta_allow_mm, status


def solve_from_sqlite(
    conn: sqlite3.Connection,
    project_name: str,
    engineer_name: str,
    load_combination: str,
    source_mode: str,
    raw_tables: dict[str, pd.DataFrame] | None = None,
) -> AnalysisResult:
    """Menjalankan analisis Direct Stiffness Method 2D dan evaluasi SNI 2847 dari SQLite in-memory."""
    if load_combination not in LOAD_COMBINATIONS:
        raise ValueError(f"Kombinasi beban '{load_combination}' tidak valid.")
    factors = LOAD_COMBINATIONS[load_combination]

    nodes, materials, sections, elements, loads = _read_model_from_sqlite(conn)
    node_order = list(nodes.keys())
    node_idx_map = {nid: idx for idx, nid in enumerate(node_order)}
    n_dof = 3 * len(node_order)

    K_global = np.zeros((n_dof, n_dof), dtype=float)
    F_nodal = np.zeros(n_dof, dtype=float)
    F_eq_global = np.zeros(n_dof, dtype=float)

    # Kelompokkan beban elemen berdasarkan elem_id
    elem_udls: dict[str, list[tuple[float, float]]] = {e.elem_id: [] for e in elements}
    elem_points: dict[str, list[tuple[float, float, float]]] = {e.elem_id: [] for e in elements}
    elem_lookup = {e.elem_id: e for e in elements}

    # Hitung properti geometri elemen
    elem_geom: dict[str, tuple[float, float, float, float, float, np.ndarray, np.ndarray]] = {}
    for elem in elements:
        ni = nodes[elem.node_i]
        nj = nodes[elem.node_j]
        dx = nj.x - ni.x
        dy = nj.y - ni.y
        L = math.hypot(dx, dy)
        if L <= 1e-9:
            raise ValueError(f"Elemen {elem.elem_id} memiliki panjang nol.")
        c = dx / L
        s = dy / L
        mat = materials[elem.mat_id]
        sec = sections[elem.sec_id]
        ea = mat.elastic_modulus_kn_m2 * sec.area_m2
        ei = mat.elastic_modulus_kn_m2 * sec.inertia_m4
        k_loc = _element_local_stiffness(ea, ei, L)
        T = _transformation_matrix(c, s)
        elem_geom[elem.elem_id] = (L, c, s, ea, ei, k_loc, T)

        dofs = [
            3 * node_idx_map[elem.node_i],
            3 * node_idx_map[elem.node_i] + 1,
            3 * node_idx_map[elem.node_i] + 2,
            3 * node_idx_map[elem.node_j],
            3 * node_idx_map[elem.node_j] + 1,
            3 * node_idx_map[elem.node_j] + 2,
        ]
        k_glob = T.T @ k_loc @ T
        K_global[np.ix_(dofs, dofs)] += k_glob

    # Terapkan faktor kombinasi beban dan distribusikan ke beban nodal / elemen
    total_applied_fx = 0.0
    total_applied_fy = 0.0

    for ld in loads:
        factor = factors.get(ld.load_case, 0.0)
        if abs(factor) < 1e-12:
            continue
        f_val = ld.value * factor

        if ld.load_type.startswith("NODAL") or ld.target_id in nodes:
            if ld.target_id not in node_idx_map:
                raise ValueError(f"Beban {ld.load_id} merujuk node '{ld.target_id}' yang tidak ada.")
            base = 3 * node_idx_map[ld.target_id]
            if ld.load_type == "NODAL_FX" or ld.direction == "GLOBAL_X":
                F_nodal[base] += f_val
                total_applied_fx += f_val
            elif ld.load_type == "NODAL_MZ" or ld.direction in {"MOMENT", "MOMENT_Z", "MZ"}:
                F_nodal[base + 2] += f_val
            else:
                sign = -1.0 if ld.direction in {"GLOBAL_Y", "GLOBAL_Y_DOWN", "GRAVITY"} else 1.0
                if ld.load_type == "NODAL_FY":
                    sign = 1.0
                F_nodal[base + 1] += sign * f_val
                total_applied_fy += sign * f_val
            continue

        if ld.target_id not in elem_lookup:
            raise ValueError(f"Beban {ld.load_id} merujuk target '{ld.target_id}' yang tidak dikenali.")

        L, c, s, _, _, _, _ = elem_geom[ld.target_id]
        px, py = _project_load_to_local(f_val, ld.direction, c, s)

        if ld.load_type in {"UDL", "DISTRIBUTED", "MERATA"}:
            elem_udls[ld.target_id].append((px, py))
            gx = c * px - s * py
            gy = s * px + c * py
            total_applied_fx += gx * L
            total_applied_fy += gy * L
        elif ld.load_type in {"POINT", "TERPUSAT", "CONCENTRATED"}:
            pos = (L / 2.0) if ld.position is None else max(0.0, min(L, float(ld.position)))
            elem_points[ld.target_id].append((px, py, pos))
            gx = c * px - s * py
            gy = s * px + c * py
            total_applied_fx += gx
            total_applied_fy += gy
        else:
            raise ValueError(f"Jenis beban '{ld.load_type}' pada {ld.load_id} belum didukung.")

    # Rakit vektor beban nodal ekuivalen global
    elem_feq_local: dict[str, np.ndarray] = {}
    for elem in elements:
        L, c, s, _, _, _, T = elem_geom[elem.elem_id]
        feq_loc = _fixed_end_equivalent_nodal_local(L, elem_udls[elem.elem_id], elem_points[elem.elem_id])
        elem_feq_local[elem.elem_id] = feq_loc
        dofs = [
            3 * node_idx_map[elem.node_i],
            3 * node_idx_map[elem.node_i] + 1,
            3 * node_idx_map[elem.node_i] + 2,
            3 * node_idx_map[elem.node_j],
            3 * node_idx_map[elem.node_j] + 1,
            3 * node_idx_map[elem.node_j] + 2,
        ]
        F_eq_global[dofs] += T.T @ feq_loc

    F_total = F_nodal + F_eq_global

    # Identifikasi DOF bebas vs terkekang
    restrained_dofs: list[int] = []
    free_dofs: list[int] = []
    for idx, nid in enumerate(node_order):
        ux_r, uy_r, rz_r = nodes[nid].restraints
        flags = (ux_r, uy_r, rz_r)
        for j, is_rest in enumerate(flags):
            dof = 3 * idx + j
            if is_rest:
                restrained_dofs.append(dof)
            else:
                free_dofs.append(dof)

    if len(restrained_dofs) < 3:
        raise ValueError(
            "Jumlah kekangan tumpuan kurang dari 3 DOF. Struktur tidak stabil secara statis."
        )

    d_global = np.zeros(n_dof, dtype=float)
    if free_dofs:
        K_ff = K_global[np.ix_(free_dofs, free_dofs)]
        F_f = F_total[free_dofs]
        try:
            cond = np.linalg.cond(K_ff)
            if not np.isfinite(cond) or cond > 1e13:
                raise np.linalg.LinAlgError("Matriks kekakuan mendekati singular.")
            d_f = np.linalg.solve(K_ff, F_f)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Struktur tidak stabil secara statis (mekanisme). Periksa jenis tumpuan dan konektivitas elemen."
            ) from exc
        d_global[free_dofs] = d_f

    # Reaksi tumpuan global: R = K * d - F_total (pada DOF terkekang)
    R_global = (K_global @ d_global) - F_total

    # Verifikasi keseimbangan global
    sum_rx = sum(R_global[3 * i] for i, nid in enumerate(node_order) if nodes[nid].restraints[0])
    sum_ry = sum(R_global[3 * i + 1] for i, nid in enumerate(node_order) if nodes[nid].restraints[1])
    equilibrium_error = {
        "sum_Fx_residual_kN": float(sum_rx + total_applied_fx),
        "sum_Fy_residual_kN": float(sum_ry + total_applied_fy),
    }

    # Bangun DataFrame Perpindahan & Reaksi
    disp_rows = []
    reac_rows = []
    for idx, nid in enumerate(node_order):
        node = nodes[nid]
        ux = d_global[3 * idx]
        uy = d_global[3 * idx + 1]
        rz = d_global[3 * idx + 2]
        disp_rows.append(
            {
                "Node": nid,
                "X (m)": round(node.x, 3),
                "Y (m)": round(node.y, 3),
                "Tumpuan": node.support,
                "ux (mm)": ux * 1000.0,
                "uy (mm)": uy * 1000.0,
                "rz (mrad)": rz * 1000.0,
            }
        )
        if any(node.restraints):
            rx = R_global[3 * idx] if node.restraints[0] else 0.0
            ry = R_global[3 * idx + 1] if node.restraints[1] else 0.0
            mz = R_global[3 * idx + 2] if node.restraints[2] else 0.0
            reac_rows.append(
                {
                    "Node": nid,
                    "Tumpuan": node.support,
                    "Rx (kN)": rx,
                    "Ry (kN)": ry,
                    "Mz (kN.m)": mz,
                }
            )

    displacements_df = pd.DataFrame(disp_rows)
    reactions_df = pd.DataFrame(reac_rows)

    # Evaluasi 25 titik sepanjang setiap elemen & Cek SNI 2847
    element_results: list[ElementResult] = []
    sni_rows = []
    summary_rows = []
    all_station_frames = []

    for elem in elements:
        ni = nodes[elem.node_i]
        nj = nodes[elem.node_j]
        mat = materials[elem.mat_id]
        sec = sections[elem.sec_id]
        L, c, s, ea, ei, k_loc, T = elem_geom[elem.elem_id]

        dofs = [
            3 * node_idx_map[elem.node_i],
            3 * node_idx_map[elem.node_i] + 1,
            3 * node_idx_map[elem.node_i] + 2,
            3 * node_idx_map[elem.node_j],
            3 * node_idx_map[elem.node_j] + 1,
            3 * node_idx_map[elem.node_j] + 2,
        ]
        d_elem_glob = d_global[dofs]
        d_elem_loc = T @ d_elem_glob
        f_end_loc = (k_loc @ d_elem_loc) - elem_feq_local[elem.elem_id]

        udls = elem_udls[elem.elem_id]
        points = elem_points[elem.elem_id]

        stations_x = np.linspace(0.0, L, 25)
        u1, v1, th1, u2, v2, th2 = d_elem_loc

        station_records = []
        v_abs_candidates = []
        m_abs_candidates = []

        for pt_idx, x_loc in enumerate(stations_x, start=1):
            xi = x_loc / L
            u_hom = (1.0 - xi) * u1 + xi * u2
            n1 = 1.0 - 3.0 * (xi ** 2) + 2.0 * (xi ** 3)
            n2 = L * (xi - 2.0 * (xi ** 2) + (xi ** 3))
            n3 = 3.0 * (xi ** 2) - 2.0 * (xi ** 3)
            n4 = L * (-(xi ** 2) + (xi ** 3))
            v_hom = n1 * v1 + n2 * th1 + n3 * v2 + n4 * th2

            u_ff, v_ff = _fixed_fixed_span_deflection(x_loc, L, ea, ei, udls, points)
            u_tot = u_hom + u_ff
            v_tot = v_hom + v_ff

            ux_g = c * u_tot - s * v_tot
            uy_g = s * u_tot + c * v_tot

            x0 = ni.x + c * x_loc
            y0 = ni.y + s * x_loc

            n_val, v_val, m_val = _evaluate_internal_forces_at_x(x_loc, f_end_loc, udls, points, True)
            v_abs_candidates.append(abs(v_val))
            m_abs_candidates.append(abs(m_val))

            station_records.append(
                {
                    "Elemen": elem.elem_id,
                    "Peran": elem.role,
                    "Titik": pt_idx,
                    "s (m)": float(x_loc),
                    "X (m)": float(x0),
                    "Y (m)": float(y0),
                    "ux_glob (mm)": float(ux_g * 1000.0),
                    "uy_glob (mm)": float(uy_g * 1000.0),
                    "u_loc (mm)": float(u_tot * 1000.0),
                    "v_loc (mm)": float(v_tot * 1000.0),
                    "N (kN)": float(n_val),
                    "V (kN)": float(v_val),
                    "M (kN.m)": float(m_val),
                }
            )

        # Pastikan ekstremum eksak di titik beban terpusat (kiri/kanan diskontinuitas) ikut diperiksa
        for _, _, a in points:
            for inc in (False, True):
                _, v_p, m_p = _evaluate_internal_forces_at_x(a, f_end_loc, udls, points, inc)
                v_abs_candidates.append(abs(v_p))
                m_abs_candidates.append(abs(m_p))

        st_df = pd.DataFrame(station_records)
        all_station_frames.append(st_df)

        n_max = float(st_df["N (kN)"].max())
        n_min = float(st_df["N (kN)"].min())
        v_max = float(st_df["V (kN)"].max())
        v_min = float(st_df["V (kN)"].min())
        m_max = float(st_df["M (kN.m)"].max())
        m_min = float(st_df["M (kN.m)"].min())

        nu_kn = max(abs(n_max), abs(n_min))
        vu_kn = max(v_abs_candidates)
        mu_knm = max(m_abs_candidates)
        delta_max_mm = float(st_df["v_loc (mm)"].abs().max())

        phi_mn, phi_vn, dcr_m, dcr_v, delta_allow_mm, status = _check_sni_2847_element(
            sec=sec,
            mat=mat,
            length_m=L,
            mu_knm=mu_knm,
            vu_kn=vu_kn,
            delta_max_mm=delta_max_mm,
        )

        wy_sum = sum(wy for _, wy in udls)
        pts_local = [(a, py) for _, py, a in points]

        element_results.append(
            ElementResult(
                elem_id=elem.elem_id,
                node_i=elem.node_i,
                node_j=elem.node_j,
                role=elem.role,
                x_i=ni.x,
                y_i=ni.y,
                x_j=nj.x,
                y_j=nj.y,
                length_m=L,
                cos_a=c,
                sin_a=s,
                b_mm=sec.b_mm,
                h_mm=sec.h_mm,
                fc_mpa=mat.fc,
                fy_mpa=mat.fy,
                stations_df=st_df,
                end_forces_local=f_end_loc,
                applied_udl_wy=wy_sum,
                applied_point_loads=pts_local,
                n_max_kn=n_max,
                n_min_kn=n_min,
                v_max_kn=v_max,
                v_min_kn=v_min,
                m_max_knm=m_max,
                m_min_knm=m_min,
                mu_knm=mu_knm,
                vu_kn=vu_kn,
                nu_kn=nu_kn,
                phi_mn_knm=phi_mn,
                phi_vn_kn=phi_vn,
                dcr_flexure=dcr_m,
                dcr_shear=dcr_v,
                delta_max_mm=delta_max_mm,
                delta_allow_mm=delta_allow_mm,
                status=status,
            )
        )

        sni_rows.append(
            {
                "Elemen": elem.elem_id,
                "Peran": elem.role,
                "L (m)": L,
                "b x h (mm)": f"{int(sec.b_mm)} x {int(sec.h_mm)}",
                "f'c / fy (MPa)": f"{mat.fc:.0f} / {mat.fy:.0f}",
                "Mu (kN.m)": mu_knm,
                "phi Mn (kN.m)": phi_mn,
                "DCR Lentur": dcr_m,
                "Vu (kN)": vu_kn,
                "phi Vn (kN)": phi_vn,
                "DCR Geser": dcr_v,
                "Delta maks (mm)": delta_max_mm,
                "Izin L/240 (mm)": delta_allow_mm,
                "Status": status,
            }
        )

        summary_rows.append(
            {
                "Elemen": elem.elem_id,
                "Peran": elem.role,
                "Node i -> j": f"{elem.node_i} -> {elem.node_j}",
                "L (m)": L,
                "N maks (kN)": n_max,
                "N min (kN)": n_min,
                "V maks (kN)": v_max,
                "V min (kN)": v_min,
                "M maks (kN.m)": m_max,
                "M min (kN.m)": m_min,
            }
        )

    sni_df = pd.DataFrame(sni_rows)
    internal_summary_df = pd.DataFrame(summary_rows)
    all_stations_df = pd.concat(all_station_frames, ignore_index=True)

    overall_status = "AMAN" if all(er.status == "AMAN" for er in element_results) else "TIDAK AMAN"
    max_dcr_m = max(er.dcr_flexure for er in element_results)
    max_dcr_v = max(er.dcr_shear for er in element_results)
    worst_def_elem = max(element_results, key=lambda er: er.delta_max_mm / max(er.delta_allow_mm, 1e-9))

    return AnalysisResult(
        project_name=project_name,
        engineer_name=engineer_name,
        load_combination=load_combination,
        source_mode=source_mode,
        nodes=nodes,
        materials=materials,
        sections=sections,
        elements=elements,
        loads=loads,
        element_results=element_results,
        displacements_df=displacements_df,
        reactions_df=reactions_df,
        sni_df=sni_df,
        internal_summary_df=internal_summary_df,
        all_stations_df=all_stations_df,
        overall_status=overall_status,
        max_dcr_flexure=max_dcr_m,
        max_dcr_shear=max_dcr_v,
        max_deflection_mm=worst_def_elem.delta_max_mm,
        max_allow_deflection_mm=worst_def_elem.delta_allow_mm,
        equilibrium_error=equilibrium_error,
        raw_tables=raw_tables or {},
    )


def analyze_quick_portal(
    project_name: str,
    engineer_name: str,
    load_combination: str,
    span_m: float,
    height_m: float,
    support_left: str,
    support_right: str,
    q_kn_m: float,
    p_kn: float,
    load_case: str,
    b_mm: float,
    h_mm: float,
    fc_mpa: float,
    fy_mpa: float,
    rho: float = 0.01,
    include_self_weight: bool = True,
) -> AnalysisResult:
    """Menjalankan analisis lengkap untuk input Portal 2D Cepat (Manual)."""
    if span_m <= 0 or height_m <= 0:
        raise ValueError("Bentang (L) dan tinggi kolom (H) harus lebih besar dari 0 m.")
    if b_mm <= 0 or h_mm <= 0:
        raise ValueError("Dimensi penampang (b, h) harus lebih besar dari 0 mm.")
    if fc_mpa <= 0 or fy_mpa <= 0:
        raise ValueError("Mutu material (f'c, fy) harus lebih besar dari 0 MPa.")

    conn, tables = build_quick_portal_sqlite(
        span_m=span_m,
        height_m=height_m,
        support_left=support_left,
        support_right=support_right,
        q_kn_m=q_kn_m,
        p_kn=p_kn,
        load_case=load_case,
        b_mm=b_mm,
        h_mm=h_mm,
        fc_mpa=fc_mpa,
        fy_mpa=fy_mpa,
        rho=rho,
        include_self_weight=include_self_weight,
    )
    try:
        return solve_from_sqlite(
            conn=conn,
            project_name=project_name,
            engineer_name=engineer_name,
            load_combination=load_combination,
            source_mode="Input Portal Cepat (Manual)",
            raw_tables=tables,
        )
    finally:
        conn.close()


def analyze_from_gsheets(
    project_name: str,
    engineer_name: str,
    load_combination: str,
    pubhtml_url: str,
) -> AnalysisResult:
    """Menjalankan analisis lengkap dari URL Google Sheets (.pubhtml -> .xlsx -> SQLite in-memory)."""
    conn, tables = load_gsheets_to_sqlite(pubhtml_url)
    try:
        return solve_from_sqlite(
            conn=conn,
            project_name=project_name,
            engineer_name=engineer_name,
            load_combination=load_combination,
            source_mode="Impor Google Sheets (.pubhtml)",
            raw_tables=tables,
        )
    finally:
        conn.close()
