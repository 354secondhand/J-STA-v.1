"""
J-STA v.1 (Jana Statica Structural Analysis)
Aplikasi web analisis struktur portal 2D berbasis Direct Stiffness Method
dan evaluasi kapasitas beton bertulang SNI 2847.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from report_pdf import DIAGRAM_TITLES, DiagramKind, build_diagram_figure, generate_pdf_report
from solver import (
    LOAD_COMBINATIONS,
    AnalysisResult,
    analyze_from_gsheets,
    analyze_quick_portal,
    generate_gsheets_template_xlsx,
)

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logojsta.svg"

DEFAULT_SETUP_PARAMS: dict[str, Any] = {
    "project_name": "Portal 2D — Analisis Struktur",
    "engineer_name": "Ir. Perencana Struktur",
    "load_combination": "1.2D + 1.6L",
    "data_source": "Opsi A — Input Portal Cepat (Manual)",
    "span_m": 6.0,
    "height_m": 4.0,
    "support_left": "Jepit",
    "support_right": "Jepit",
    "q_kn_m": 18.0,
    "p_kn": 25.0,
    "load_case": "LIVE",
    "b_mm": 300.0,
    "h_mm": 500.0,
    "fc_mpa": 25.0,
    "fy_mpa": 400.0,
    "rho_pct": 1.0,
    "include_self_weight": True,
    "gsheets_url": "",
}

DIAGRAM_OPTIONS: list[tuple[DiagramKind, str]] = [
    ("loads", "Skema Beban"),
    ("reactions", "Reaksi Tumpuan"),
    ("nfd", "NFD"),
    ("sfd", "SFD"),
    ("bmd", "BMD"),
    ("deformed", "Bentuk Deformasi"),
]


st.set_page_config(
    page_title="J-STA v.1 — Jana Statica Structural Analysis",
    page_icon=":material/architecture:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Menginisialisasi state sesi aplikasi di satu titik terpusat."""
    st.session_state.setdefault("project_initialized", False)
    st.session_state.setdefault("open_setup_dialog", False)
    st.session_state.setdefault("analysis_result", None)
    st.session_state.setdefault("setup_params", dict(DEFAULT_SETUP_PARAMS))
    st.session_state.setdefault("export_cache_key", None)
    st.session_state.setdefault("cached_excel_bytes", None)
    st.session_state.setdefault("cached_pdf_bytes", None)


def _clear_dialog_widget_keys() -> None:
    """Membersihkan key sementara widget dialog agar sinkron saat dibuka ulang."""
    for key in list(st.session_state.keys()):
        if str(key).startswith("dlg_"):
            del st.session_state[key]


def _render_brand_logo(compact: bool = False) -> None:
    """Menampilkan logo SVG aplikasi dengan fallback teks jika berkas tidak ditemukan."""
    if LOGO_PATH.is_file():
        st.image(
            str(LOGO_PATH),
            width=180 if compact else 220,
            alt="Logo J-STA v.1 Jana Statica Structural Analysis",
        )
    else:
        if compact:
            st.markdown("### **J-STA v.1**")
            st.caption("Jana Statica Structural Analysis")
        else:
            st.markdown("## **J-STA v.1** — Jana Statica Structural Analysis")


def _build_excel_export(result: AnalysisResult) -> bytes:
    """Menyusun rekap analisis struktur ke berkas Excel multi-sheet (.xlsx)."""
    meta_df = pd.DataFrame(
        [
            {"Parameter": "Nama Proyek", "Nilai": result.project_name},
            {"Parameter": "Engineer / Perencana", "Nilai": result.engineer_name},
            {"Parameter": "Sumber Data", "Nilai": result.source_mode},
            {"Parameter": "Kombinasi Beban SNI 2847", "Nilai": result.load_combination},
            {"Parameter": "Status Kelayakan Struktur", "Nilai": result.overall_status},
            {"Parameter": "DCR Lentur Maksimum", "Nilai": round(result.max_dcr_flexure, 4)},
            {"Parameter": "DCR Geser Maksimum", "Nilai": round(result.max_dcr_shear, 4)},
            {"Parameter": "Lendutan Maksimum (mm)", "Nilai": round(result.max_deflection_mm, 4)},
            {"Parameter": "Batas Lendutan L/240 (mm)", "Nilai": round(result.max_allow_deflection_mm, 4)},
        ]
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        meta_df.to_excel(writer, sheet_name="Ringkasan_Proyek", index=False)
        result.sni_df.to_excel(writer, sheet_name="Cek_SNI_2847", index=False)
        result.internal_summary_df.to_excel(writer, sheet_name="Rekap_Gaya_Dalam", index=False)
        result.reactions_df.to_excel(writer, sheet_name="Reaksi_Tumpuan", index=False)
        result.displacements_df.to_excel(writer, sheet_name="Perpindahan_Titik", index=False)
        result.all_stations_df.to_excel(writer, sheet_name="Gaya_Dalam_25_Titik", index=False)
    return buf.getvalue()


@st.dialog("Setup Awal Proyek & Parameter Struktur", width="large")
def setup_project_dialog() -> None:
    """Pop-up awal untuk konfigurasi proyek, sumber data, dan eksekusi solver."""
    params: dict[str, Any] = st.session_state["setup_params"]

    st.caption(
        "Lengkapi identitas proyek dan parameter struktur untuk menjalankan analisis "
        "Direct Stiffness Method 2D serta pengecekan kapasitas SNI 2847."
    )

    with st.container(border=True):
        st.markdown("**1. Identitas Proyek & Kombinasi Beban**")
        col_p1, col_p2, col_p3 = st.columns([2.1, 1.9, 1.8])
        project_name = col_p1.text_input(
            "Nama Proyek",
            value=str(params["project_name"]),
            key="dlg_project_name",
        )
        engineer_name = col_p2.text_input(
            "Nama Engineer / Perencana",
            value=str(params["engineer_name"]),
            key="dlg_engineer_name",
        )
        combo_options = list(LOAD_COMBINATIONS.keys())
        combo_idx = combo_options.index(params["load_combination"]) if params["load_combination"] in combo_options else 0
        load_combination = col_p3.selectbox(
            "Kombinasi Beban SNI 2847",
            options=combo_options,
            index=combo_idx,
            key="dlg_load_combination",
        )

    source_options = ["Opsi A — Input Portal Cepat (Manual)", "Opsi B — Impor Google Sheets"]
    default_src = params["data_source"] if params["data_source"] in source_options else source_options[0]
    data_source = st.segmented_control(
        "2. Sumber Data Struktur",
        options=source_options,
        default=default_src,
        key="dlg_data_source",
        width="stretch",
    )
    if data_source is None:
        data_source = default_src

    if data_source == source_options[0]:
        with st.container(border=True):
            st.markdown("**Geometri Portal & Kondisi Tumpuan**")
            g1, g2, g3, g4 = st.columns(4)
            span_m = g1.number_input(
                "Jarak Bentang L (m)",
                min_value=0.5,
                max_value=50.0,
                value=float(params["span_m"]),
                step=0.5,
                key="dlg_span_m",
            )
            height_m = g2.number_input(
                "Tinggi Kolom H (m)",
                min_value=0.5,
                max_value=30.0,
                value=float(params["height_m"]),
                step=0.5,
                key="dlg_height_m",
            )
            sup_opts = ["Jepit", "Sendi", "Roll"]
            sup_l_idx = sup_opts.index(params["support_left"]) if params["support_left"] in sup_opts else 0
            sup_r_idx = sup_opts.index(params["support_right"]) if params["support_right"] in sup_opts else 0
            support_left = g3.selectbox("Tumpuan Kiri", sup_opts, index=sup_l_idx, key="dlg_support_left")
            support_right = g4.selectbox("Tumpuan Kanan", sup_opts, index=sup_r_idx, key="dlg_support_right")

            st.markdown("**Pembebanan Balok**")
            l1, l2, l3 = st.columns(3)
            q_kn_m = l1.number_input(
                "Beban Merata Balok q (kN/m)",
                min_value=0.0,
                max_value=1000.0,
                value=float(params["q_kn_m"]),
                step=1.0,
                key="dlg_q_kn_m",
            )
            p_kn = l2.number_input(
                "Beban Terpusat Tengah Bentang P (kN)",
                min_value=0.0,
                max_value=5000.0,
                value=float(params["p_kn"]),
                step=5.0,
                key="dlg_p_kn",
            )
            case_opts = ["LIVE", "DEAD"]
            case_idx = case_opts.index(params["load_case"]) if params["load_case"] in case_opts else 0
            load_case = l3.selectbox("Kasus Beban (q & P)", case_opts, index=case_idx, key="dlg_load_case")

            st.markdown("**Penampang & Mutu Material Beton Bertulang**")
            m1, m2, m3, m4 = st.columns(4)
            b_mm = m1.number_input(
                "Lebar Penampang b (mm)",
                min_value=100.0,
                max_value=2000.0,
                value=float(params["b_mm"]),
                step=25.0,
                key="dlg_b_mm",
            )
            h_mm = m2.number_input(
                "Tinggi Penampang h (mm)",
                min_value=150.0,
                max_value=3000.0,
                value=float(params["h_mm"]),
                step=25.0,
                key="dlg_h_mm",
            )
            fc_mpa = m3.number_input(
                "Mutu Beton f'c (MPa)",
                min_value=15.0,
                max_value=90.0,
                value=float(params["fc_mpa"]),
                step=2.5,
                key="dlg_fc_mpa",
            )
            fy_mpa = m4.number_input(
                "Mutu Baja fy (MPa)",
                min_value=240.0,
                max_value=600.0,
                value=float(params["fy_mpa"]),
                step=20.0,
                key="dlg_fy_mpa",
            )

        with st.expander("Parameter Lanjutan Penampang & Berat Sendiri", expanded=False):
            adv1, adv2 = st.columns(2, vertical_alignment="bottom")
            rho_pct = adv1.number_input(
                "Rasio Tulangan Tarik rho (%)",
                min_value=0.3,
                max_value=4.0,
                value=float(params["rho_pct"]),
                step=0.1,
                key="dlg_rho_pct",
            )
            include_sw = adv2.checkbox(
                "Hitung berat sendiri beton (DL = 24 kN/m3)",
                value=bool(params["include_self_weight"]),
                key="dlg_include_sw",
            )
        gsheets_url = str(params["gsheets_url"])
    else:
        with st.container(border=True):
            st.markdown("**Impor Model Multi-Elemen dari Google Sheets**")
            gsheets_url = st.text_input(
                "URL Publish to the Web (.pubhtml)",
                value=str(params["gsheets_url"]),
                placeholder="https://docs.google.com/spreadsheets/d/e/2PACX-.../pubhtml",
                key="dlg_gsheets_url",
            )
            st.info(
                "URL `.pubhtml` akan dikonversi otomatis ke `.xlsx` dan dimuat ke database SQLite "
                "in-memory dengan 5 tabel: `Nodes`, `Materials`, `Sections`, `Elements`, dan `Loads`.",
                icon=":material/database:",
            )
            st.download_button(
                "Unduh Template Excel 5-Sheet (.xlsx)",
                data=generate_gsheets_template_xlsx(),
                file_name="template_jsta_5sheet.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                key="dlg_download_template",
            )
        # Pertahankan nilai manual sebelumnya agar tidak hilang
        span_m = float(params["span_m"])
        height_m = float(params["height_m"])
        support_left = str(params["support_left"])
        support_right = str(params["support_right"])
        q_kn_m = float(params["q_kn_m"])
        p_kn = float(params["p_kn"])
        load_case = str(params["load_case"])
        b_mm = float(params["b_mm"])
        h_mm = float(params["h_mm"])
        fc_mpa = float(params["fc_mpa"])
        fy_mpa = float(params["fy_mpa"])
        rho_pct = float(params["rho_pct"])
        include_sw = bool(params["include_self_weight"])

    st.space("small")
    submitted = st.button(
        "Simpan & Jalankan Analisis",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        key="dlg_submit_analysis",
    )

    if submitted:
        if not project_name.strip():
            st.error("Nama Proyek wajib diisi.")
            return
        if not engineer_name.strip():
            st.error("Nama Engineer / Perencana wajib diisi.")
            return

        updated_params = {
            "project_name": project_name.strip(),
            "engineer_name": engineer_name.strip(),
            "load_combination": load_combination,
            "data_source": data_source,
            "span_m": span_m,
            "height_m": height_m,
            "support_left": support_left,
            "support_right": support_right,
            "q_kn_m": q_kn_m,
            "p_kn": p_kn,
            "load_case": load_case,
            "b_mm": b_mm,
            "h_mm": h_mm,
            "fc_mpa": fc_mpa,
            "fy_mpa": fy_mpa,
            "rho_pct": rho_pct,
            "include_self_weight": include_sw,
            "gsheets_url": gsheets_url.strip(),
        }

        try:
            with st.spinner("Menjalankan solver Direct Stiffness Method 2D & evaluasi SNI 2847..."):
                if data_source == source_options[0]:
                    result = analyze_quick_portal(
                        project_name=updated_params["project_name"],
                        engineer_name=updated_params["engineer_name"],
                        load_combination=load_combination,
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
                        rho=rho_pct / 100.0,
                        include_self_weight=include_sw,
                    )
                else:
                    result = analyze_from_gsheets(
                        project_name=updated_params["project_name"],
                        engineer_name=updated_params["engineer_name"],
                        load_combination=load_combination,
                        pubhtml_url=updated_params["gsheets_url"],
                    )
        except Exception as exc:
            st.error(f"Analisis gagal: {exc}", icon=":material/error:")
            return

        st.session_state["setup_params"] = updated_params
        st.session_state["analysis_result"] = result
        st.session_state["project_initialized"] = True
        st.session_state["open_setup_dialog"] = False
        st.session_state["export_cache_key"] = None
        st.session_state["cached_excel_bytes"] = None
        st.session_state["cached_pdf_bytes"] = None
        _clear_dialog_widget_keys()
        st.rerun()


def _request_open_dialog() -> None:
    """Callback untuk memicu pembukaan kembali pop-up setup proyek."""
    st.session_state["open_setup_dialog"] = True


def _render_sidebar(result: AnalysisResult | None) -> None:
    """Merender sidebar navigasi informasi proyek dan kontrol pop-up."""
    with st.sidebar:
        _render_brand_logo(compact=True)
        st.divider()
        st.button(
            "⚙️ Ubah Parameter Awal (Pop-Up)",
            on_click=_request_open_dialog,
            width="stretch",
            type="secondary",
            key="btn_reopen_sidebar",
        )
        if result is not None:
            st.space("small")
            st.markdown("**Ringkasan Proyek Aktif**")
            st.table(
                {
                    "Proyek": result.project_name,
                    "Engineer": result.engineer_name,
                    "Kombinasi": result.load_combination,
                    "Elemen": f"{len(result.element_results)} batang",
                    "Status": result.overall_status,
                },
                border="horizontal",
                width="content",
            )
            st.caption("Metode: Direct Stiffness Method 2D (3 DOF/node) | Evaluasi: SNI 2847")
        else:
            st.info("Lengkapi pop-up setup awal untuk memulai analisis struktur.")


def _render_diagram_section(result: AnalysisResult) -> None:
    """Merender kontrol visibilitas dan 6 diagram struktur (Grid 2x3 atau Vertikal)."""
    st.subheader("Visualisasi Diagram Struktur")
    theme_type = getattr(st.context.theme, "type", None) or "light"

    ctrl_col1, ctrl_col2 = st.columns([1.4, 2.6], vertical_alignment="bottom")
    layout_mode = ctrl_col1.segmented_control(
        "Susunan Diagram",
        options=["Berjajar (Grid 2x3)", "Bersusun (Vertikal)"],
        default="Berjajar (Grid 2x3)",
        key="diagram_layout_mode",
        width="stretch",
    )
    if layout_mode is None:
        layout_mode = "Berjajar (Grid 2x3)"

    with ctrl_col2.container():
        st.caption("Pilih Diagram yang Ditampilkan")
        chk_cols = st.columns(6)
        selected_kinds: list[DiagramKind] = []
        for idx, (kind, label) in enumerate(DIAGRAM_OPTIONS):
            if chk_cols[idx].checkbox(label, value=True, key=f"chk_diag_{kind}"):
                selected_kinds.append(kind)

    if not selected_kinds:
        st.info("Centang minimal satu diagram untuk ditampilkan.", icon=":material/info:")
        return

    if layout_mode == "Berjajar (Grid 2x3)":
        for i in range(0, len(selected_kinds), 2):
            row_kinds = selected_kinds[i : i + 2]
            cols = st.columns(2)
            for col, kind in zip(cols, row_kinds):
                with col.container(border=True):
                    fig = build_diagram_figure(result, kind, theme_mode=theme_type, figsize=(5.8, 4.1))
                    st.pyplot(
                        fig,
                        clear_figure=True,
                        width="stretch",
                        alt=f"{DIAGRAM_TITLES[kind]} untuk proyek {result.project_name}",
                    )
                    plt.close(fig)
    else:
        for kind in selected_kinds:
            with st.container(border=True):
                fig = build_diagram_figure(result, kind, theme_mode=theme_type, figsize=(9.2, 4.4))
                st.pyplot(
                    fig,
                    clear_figure=True,
                    width="stretch",
                    alt=f"{DIAGRAM_TITLES[kind]} untuk proyek {result.project_name}",
                )
                plt.close(fig)


def _render_results_tabs(result: AnalysisResult) -> None:
    """Merender tab Gaya Dalam, Cek SNI 2847, Perpindahan & Reaksi, dan Ekspor Laporan."""
    tab_forces, tab_sni, tab_disp, tab_export = st.tabs(
        ["Gaya Dalam (N, V, M)", "Cek SNI 2847", "Perpindahan & Reaksi", "Ekspor Laporan"],
        on_change="rerun",
        key="results_tabs",
    )

    if tab_forces.open:
        with tab_forces:
            st.markdown("**Ringkasan Gaya Dalam Ekstrem per Elemen**")
            st.dataframe(
                result.internal_summary_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "L (m)": st.column_config.NumberColumn(format="%.2f"),
                    "N maks (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "N min (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "V maks (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "V min (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "M maks (kN.m)": st.column_config.NumberColumn(format="%.2f"),
                    "M min (kN.m)": st.column_config.NumberColumn(format="%.2f"),
                },
                alt="Ringkasan gaya dalam aksial, geser, dan momen maksimum minimum tiap elemen",
            )

            st.space("small")
            elem_choices = ["Semua Elemen"] + [er.elem_id for er in result.element_results]
            chosen_elem = st.selectbox(
                "Filter Distribusi 25 Titik per Elemen",
                options=elem_choices,
                key="filter_station_elem",
            )
            station_view = (
                result.all_stations_df
                if chosen_elem == "Semua Elemen"
                else result.all_stations_df[result.all_stations_df["Elemen"] == chosen_elem]
            )
            st.dataframe(
                station_view,
                hide_index=True,
                width="stretch",
                column_config={
                    "s (m)": st.column_config.NumberColumn(format="%.3f"),
                    "X (m)": st.column_config.NumberColumn(format="%.3f"),
                    "Y (m)": st.column_config.NumberColumn(format="%.3f"),
                    "ux_glob (mm)": st.column_config.NumberColumn(format="%.4f"),
                    "uy_glob (mm)": st.column_config.NumberColumn(format="%.4f"),
                    "u_loc (mm)": st.column_config.NumberColumn(format="%.4f"),
                    "v_loc (mm)": st.column_config.NumberColumn(format="%.4f"),
                    "N (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "V (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "M (kN.m)": st.column_config.NumberColumn(format="%.2f"),
                },
                alt="Tabel distribusi gaya dalam dan deformasi pada 25 titik sepanjang elemen",
            )

    if tab_sni.open:
        with tab_sni:
            st.markdown(
                r"**Evaluasi Kapasitas Lentur ($\phi M_n$, $\phi=0.90$), Geser ($\phi V_n$, $\phi=0.75$), "
                r"dan Lendutan Izin ($L/240$) — SNI 2847**"
            )
            st.dataframe(
                result.sni_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "L (m)": st.column_config.NumberColumn(format="%.2f"),
                    "Mu (kN.m)": st.column_config.NumberColumn(format="%.2f"),
                    "phi Mn (kN.m)": st.column_config.NumberColumn(format="%.2f"),
                    "DCR Lentur": st.column_config.ProgressColumn(
                        "DCR Lentur", format="%.3f", min_value=0.0, max_value=1.5
                    ),
                    "Vu (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "phi Vn (kN)": st.column_config.NumberColumn(format="%.2f"),
                    "DCR Geser": st.column_config.ProgressColumn(
                        "DCR Geser", format="%.3f", min_value=0.0, max_value=1.5
                    ),
                    "Delta maks (mm)": st.column_config.NumberColumn(format="%.3f"),
                    "Izin L/240 (mm)": st.column_config.NumberColumn(format="%.2f"),
                },
                alt="Evaluasi kapasitas lentur, geser, DCR, dan status kelayakan SNI 2847 per elemen",
            )

    if tab_disp.open:
        with tab_disp:
            col_r, col_d = st.columns(2)
            with col_r:
                st.markdown("**Reaksi Tumpuan**")
                st.dataframe(
                    result.reactions_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Rx (kN)": st.column_config.NumberColumn(format="%.3f"),
                        "Ry (kN)": st.column_config.NumberColumn(format="%.3f"),
                        "Mz (kN.m)": st.column_config.NumberColumn(format="%.3f"),
                    },
                    alt="Tabel reaksi tumpuan horizontal, vertikal, dan momen",
                )
            with col_d:
                st.markdown("**Perpindahan Titik Simpul (Nodes)**")
                st.dataframe(
                    result.displacements_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "X (m)": st.column_config.NumberColumn(format="%.2f"),
                        "Y (m)": st.column_config.NumberColumn(format="%.2f"),
                        "ux (mm)": st.column_config.NumberColumn(format="%.4f"),
                        "uy (mm)": st.column_config.NumberColumn(format="%.4f"),
                        "rz (mrad)": st.column_config.NumberColumn(format="%.4f"),
                    },
                    alt="Tabel perpindahan translasi dan rotasi pada setiap titik simpul",
                )

            if result.raw_tables:
                with st.expander("Inspeksi Tabel SQLite In-Memory (Nodes, Materials, Sections, Elements, Loads)", expanded=False):
                    for tbl_name, tbl_df in result.raw_tables.items():
                        st.caption(f"Tabel `{tbl_name}` ({len(tbl_df)} baris)")
                        st.dataframe(
                            tbl_df,
                            hide_index=True,
                            width="stretch",
                            alt=f"Isi tabel SQLite in-memory {tbl_name}",
                        )

    if tab_export.open:
        with tab_export:
            cache_sig = (
                result.project_name,
                result.engineer_name,
                result.load_combination,
                result.source_mode,
                round(result.max_dcr_flexure, 6),
                round(result.max_dcr_shear, 6),
            )
            if st.session_state.get("export_cache_key") != cache_sig:
                with st.spinner("Menyiapkan berkas ekspor Excel & Laporan PDF A4..."):
                    st.session_state["cached_excel_bytes"] = _build_excel_export(result)
                    st.session_state["cached_pdf_bytes"] = generate_pdf_report(result)
                    st.session_state["export_cache_key"] = cache_sig

            safe_slug = "".join(c if c.isalnum() else "_" for c in result.project_name).strip("_") or "JSTA_Report"
            ex1, ex2 = st.columns(2)
            with ex1.container(border=True, height="stretch"):
                st.markdown("**Rekap Numerik Excel (`.xlsx`)**")
                st.caption(
                    "Berisi sheet Ringkasan Proyek, Cek SNI 2847, Rekap Gaya Dalam, "
                    "Reaksi Tumpuan, Perpindahan Titik, dan tabel 25 titik per elemen."
                )
                st.space("stretch")
                st.download_button(
                    "Unduh Rekap Excel (.xlsx)",
                    data=st.session_state["cached_excel_bytes"],
                    file_name=f"{safe_slug}_Rekap.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="secondary",
                    icon=":material/table_view:",
                    width="stretch",
                    key="btn_download_excel",
                )

            with ex2.container(border=True, height="stretch"):
                st.markdown("**Laporan Teknik PDF A4 Ber-Kop (`.pdf`)**")
                st.caption(
                    "Dokumen A4 siap cetak dilengkapi kop surat J-STA v.1, ringkasan proyek, "
                    "6 diagram struktur resolusi tinggi, tabel SNI 2847, serta kolom pengesahan."
                )
                st.space("stretch")
                st.download_button(
                    "Unduh Laporan PDF Ber-Kop (.pdf)",
                    data=st.session_state["cached_pdf_bytes"],
                    file_name=f"{safe_slug}_Laporan_SNI2847.pdf",
                    mime="application/pdf",
                    type="primary",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                    key="btn_download_pdf",
                )


def main() -> None:
    """Titik masuk utama tampilan aplikasi Streamlit J-STA v.1."""
    _init_session_state()

    # Pop-up otomatis saat pertama dibuka atau ketika tombol buka ulang ditekan
    should_open_dialog = (not st.session_state.get("project_initialized", False)) or bool(
        st.session_state.pop("open_setup_dialog", False)
    )

    result: AnalysisResult | None = st.session_state.get("analysis_result")
    _render_sidebar(result)

    # Header Utama
    hdr_left, hdr_right = st.columns([3.2, 1.4], vertical_alignment="center")
    with hdr_left:
        _render_brand_logo(compact=False)
        if result is not None:
            st.title(result.project_name)
            st.caption(
                f"Engineer: **{result.engineer_name}** | Kombinasi: **{result.load_combination}** | "
                f"Sumber: {result.source_mode}"
            )
        else:
            st.title("J-STA v.1 — Analisis Struktur Portal 2D")
            st.caption("Direct Stiffness Method (3 DOF/node) & Evaluasi Beton Bertulang SNI 2847")

    with hdr_right:
        with st.container(horizontal_alignment="right"):
            st.button(
                "⚙️ Ubah Parameter Awal (Pop-Up)",
                on_click=_request_open_dialog,
                type="primary" if result is None else "secondary",
                width="stretch",
                key="btn_reopen_header",
            )

    if should_open_dialog:
        setup_project_dialog()

    if result is None:
        st.space("medium")
        with st.container(border=True):
            st.subheader("Menunggu Setup Awal Proyek")
            st.write(
                "Silakan lengkapi parameter struktur pada jendela pop-up **Setup Awal Proyek & Parameter Struktur**. "
                "Jika pop-up tertutup, klik tombol **⚙️ Ubah Parameter Awal (Pop-Up)** di kanan atas atau sidebar."
            )
            st.button(
                "Buka Setup Awal Proyek",
                on_click=_request_open_dialog,
                type="primary",
                icon=":material/tune:",
                key="btn_reopen_empty_state",
            )
        return

    # KPI Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    status_delta = "Memenuhi SNI 2847" if result.overall_status == "AMAN" else "Melebihi Kapasitas"
    status_color = "normal" if result.overall_status == "AMAN" else "inverse"
    k1.metric(
        "Status Kelayakan",
        result.overall_status,
        delta=status_delta,
        delta_color=status_color,
        border=True,
        height="stretch",
    )

    worst_m_elem = max(result.element_results, key=lambda er: er.dcr_flexure)
    k2.metric(
        "DCR Lentur Maksimum",
        f"{result.max_dcr_flexure:.3f}",
        delta=f"Mu {worst_m_elem.mu_knm:.1f} / phi Mn {worst_m_elem.phi_mn_knm:.1f} kNm",
        delta_color="normal" if result.max_dcr_flexure <= 1.0 else "inverse",
        border=True,
        height="stretch",
    )

    worst_v_elem = max(result.element_results, key=lambda er: er.dcr_shear)
    k3.metric(
        "DCR Geser Maksimum",
        f"{result.max_dcr_shear:.3f}",
        delta=f"Vu {worst_v_elem.vu_kn:.1f} / phi Vn {worst_v_elem.phi_vn_kn:.1f} kN",
        delta_color="normal" if result.max_dcr_shear <= 1.0 else "inverse",
        border=True,
        height="stretch",
    )

    k4.metric(
        "Lendutan Maksimum",
        f"{result.max_deflection_mm:.2f} mm",
        delta=f"Izin L/240 = {result.max_allow_deflection_mm:.2f} mm",
        delta_color="normal" if result.max_deflection_mm <= result.max_allow_deflection_mm else "inverse",
        border=True,
        height="stretch",
    )

    st.space("small")
    _render_diagram_section(result)
    st.space("small")
    _render_results_tabs(result)


main()
