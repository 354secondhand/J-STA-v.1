"""Pengujian terpadu untuk solver.py, report_pdf.py, dan app.py (AppTest)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import solver
from report_pdf import build_diagram_figure, generate_pdf_report


class TestSolverAndPdf(unittest.TestCase):
    def test_quick_portal_equilibrium_and_25_points(self) -> None:
        res = solver.analyze_quick_portal(
            project_name="Uji Portal",
            engineer_name="Engineer Uji",
            load_combination="1.2D + 1.6L",
            span_m=6.0,
            height_m=4.0,
            support_left="Jepit",
            support_right="Jepit",
            q_kn_m=15.0,
            p_kn=20.0,
            load_case="LIVE",
            b_mm=300.0,
            h_mm=500.0,
            fc_mpa=25.0,
            fy_mpa=400.0,
            rho=0.01,
            include_self_weight=True,
        )
        self.assertEqual(len(res.element_results), 3)
        for er in res.element_results:
            self.assertEqual(len(er.stations_df), 25)
        self.assertAlmostEqual(res.equilibrium_error["sum_Fx_residual_kN"], 0.0, places=5)
        self.assertAlmostEqual(res.equilibrium_error["sum_Fy_residual_kN"], 0.0, places=5)

    def test_simply_supported_beam_exact_hand_formula(self) -> None:
        import pandas as pd

        L = 6.0
        q = 10.0
        P = 24.0
        fc = 25.0
        b_mm, h_mm = 300.0, 500.0
        E_kn_m2 = 4700.0 * math.sqrt(fc) * 1000.0
        I_m4 = (0.3 * (0.5 ** 3)) / 12.0
        EI = E_kn_m2 * I_m4

        tables = {
            "Nodes": pd.DataFrame(
                [
                    {"node_id": "N1", "x": 0.0, "y": 0.0, "support": "Sendi"},
                    {"node_id": "N2", "x": L, "y": 0.0, "support": "Roll"},
                ]
            ),
            "Materials": pd.DataFrame([{"mat_id": "M1", "fc": fc, "fy": 400.0}]),
            "Sections": pd.DataFrame([{"sec_id": "S1", "b": b_mm, "h": h_mm}]),
            "Elements": pd.DataFrame(
                [{"elem_id": "B1", "node_i": "N1", "node_j": "N2", "mat_id": "M1", "sec_id": "S1", "role": "Balok"}]
            ),
            "Loads": pd.DataFrame(
                [
                    {"load_id": "L1", "target_id": "B1", "load_type": "UDL", "load_case": "LIVE", "value": q, "position": None, "direction": "GLOBAL_Y"},
                    {"load_id": "L2", "target_id": "B1", "load_type": "POINT", "load_case": "LIVE", "value": P, "position": L / 2.0, "direction": "GLOBAL_Y"},
                ]
            ),
        }
        conn = solver._create_sqlite_from_frames(tables)
        try:
            res = solver.solve_from_sqlite(conn, "Balok Sederhana", "Tester", "1.0D + 1.0L (Service)", "Test", tables)
        finally:
            conn.close()

        er = res.element_results[0]
        expected_m_mid = (q * L * L) / 8.0 + (P * L) / 4.0
        expected_delta_m = (5.0 * q * (L ** 4)) / (384.0 * EI) + (P * (L ** 3)) / (48.0 * EI)

        self.assertAlmostEqual(er.m_max_knm, expected_m_mid, places=4)
        self.assertAlmostEqual(er.delta_max_mm, expected_delta_m * 1000.0, places=4)

    def test_pubhtml_conversion_and_sqlite_import(self) -> None:
        pub = "https://docs.google.com/spreadsheets/d/e/2PACX-1vTestSampleKey/pubhtml"
        xlsx_url = solver.convert_pubhtml_to_xlsx_url(pub)
        self.assertEqual(xlsx_url, "https://docs.google.com/spreadsheets/d/e/2PACX-1vTestSampleKey/pub?output=xlsx")

        template_bytes = solver.generate_gsheets_template_xlsx()
        mock_resp = MagicMock()
        mock_resp.content = template_bytes
        mock_resp.raise_for_status = MagicMock()

        with patch("solver.requests.get", return_value=mock_resp):
            res = solver.analyze_from_gsheets(
                project_name="Proyek Sheets",
                engineer_name="Ir. Sheets",
                load_combination="1.2D + 1.6L",
                pubhtml_url=pub,
            )
        self.assertEqual(len(res.element_results), 3)
        self.assertIn("Nodes", res.raw_tables)
        self.assertIn("Loads", res.raw_tables)

    def test_pdf_and_diagrams(self) -> None:
        res = solver.analyze_quick_portal(
            project_name="Portal PDF",
            engineer_name="Ir. PDF",
            load_combination="1.2D + 1.6L",
            span_m=6.0,
            height_m=4.0,
            support_left="Sendi",
            support_right="Sendi",
            q_kn_m=15.0,
            p_kn=20.0,
            load_case="LIVE",
            b_mm=300.0,
            h_mm=500.0,
            fc_mpa=25.0,
            fy_mpa=400.0,
        )
        for mode in ("light", "dark"):
            for kind in ("loads", "reactions", "nfd", "sfd", "bmd", "deformed"):
                fig = build_diagram_figure(res, kind, theme_mode=mode)
                plt.close(fig)

        pdf_bytes = generate_pdf_report(res)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 10000)


class TestStreamlitApp(unittest.TestCase):
    def test_initial_dialog_and_submit_flow(self) -> None:
        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path, default_timeout=15).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.session_state["project_initialized"])

        # Tombol submit di dalam pop-up awal harus ada dan bisa dijalankan
        at.button(key="dlg_submit_analysis").click().run(timeout=15)
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["project_initialized"])
        self.assertGreaterEqual(len(at.metric), 4)

        # Buka ulang dialog lewat tombol header
        at.button(key="btn_reopen_header").click().run(timeout=15)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
