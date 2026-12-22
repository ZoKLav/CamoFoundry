from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget
)

import camo_engine as engine


class NamedSlider(QWidget):
    def __init__(self, label: str, key: str, minimum: int, maximum: int, value: int, suffix: str = "%"):
        super().__init__()
        self.key = key
        self.name = QLabel(label)
        self.name.setMinimumWidth(165)
        self.value_label = QLabel("")
        self.value_label.setMinimumWidth(48)
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.suffix = suffix
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(value)
        self.slider.valueChanged.connect(self._update_text)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.name)
        row.addWidget(self.slider, 1)
        row.addWidget(self.value_label)
        self._update_text(value)

    def _update_text(self, v: int) -> None:
        self.value_label.setText(f"{v}{self.suffix}" if self.suffix else str(v))

    def value(self) -> int:
        return int(self.slider.value())

    def setValue(self, value: int) -> None:
        self.slider.setValue(int(value))


PATTERN_PANELS = {
    "Blob / Organic": [
        ("Patch scale", "blob_scale", 1, 100, 52, "%"),
        ("Field coverage", "blob_coverage", 1, 100, 62, "%"),
        ("Internal detail", "blob_detail", 0, 100, 45, "%"),
        ("Color separation", "blob_contrast", 0, 100, 50, "%"),
        ("Edge character", "blob_edge_character", 0, 100, 15, "%"),
        ("Shape breakup", "blob_breakup", 0, 100, 70, "%"),
    ],
    "Woodland": [
        ("Patch scale", "woodland_patch_scale", 1, 100, 54, "%"),
        ("Layer coverage", "woodland_layer_coverage", 1, 100, 64, "%"),
        ("Edge breakup", "woodland_edge_breakup", 0, 100, 72, "%"),
        ("Color separation", "woodland_contrast", 0, 100, 52, "%"),
        ("Fine outline presence", "woodland_outline_presence", 0, 100, 35, "%"),
        ("Edge character", "woodland_edge_character", 0, 100, 16, "%"),
    ],
    "Tiger Stripe": [
        ("Band width", "tiger_band_width", 1, 100, 48, "%"),
        ("Band spacing", "tiger_band_spacing", 1, 100, 36, "%"),
        ("Directional flow", "tiger_band_flow", 0, 100, 28, "%"),
        ("Broken-band breakup", "tiger_breakup", 0, 100, 76, "%"),
        ("Edge texture", "tiger_edge_texture", 0, 100, 42, "%"),
        ("Band angle", "tiger_angle", -45, 45, 0, "°"),
    ],
    "Spray Paint": [
        ("Paint coverage", "spray_pass_coverage", 1, 100, 58, "%"),
        ("Stroke length", "spray_stroke_length", 1, 100, 62, "%"),
        ("Stroke width", "spray_stroke_width", 1, 100, 40, "%"),
        ("Overspray softness", "spray_overspray", 0, 100, 48, "%"),
        ("Nozzle spatter", "spray_nozzle_spatter", 0, 100, 22, "%"),
        ("Spray angle", "spray_angle", -45, 45, 0, "°"),
    ],
    "Digital": [
        ("Pixel module size", "digital_module_size", 1, 100, 38, "%"),
        ("Macro shape scale", "digital_macro_scale", 1, 100, 46, "%"),
        ("Cluster coverage", "digital_cluster_coverage", 1, 100, 60, "%"),
        ("Micro breakup", "digital_micro_breakup", 0, 100, 54, "%"),
        ("Palette stepping", "digital_palette_steps", 0, 100, 50, "%"),
        ("Edge softness", "digital_edge_character", 0, 100, 5, "%"),
    ],
    "Flecktarn": [
        ("Fleck size", "flecktarn_fleck_size", 1, 100, 44, "%"),
        ("Fleck amount", "flecktarn_fleck_density", 1, 100, 82, "%"),
        ("Print coverage", "flecktarn_cluster_pressure", 1, 100, 78, "%"),
        ("Color layering", "flecktarn_layer_balance", 0, 100, 58, "%"),
        ("Fine speckle fill", "flecktarn_speckle", 0, 100, 70, "%"),
        ("Print softness", "flecktarn_print_softness", 0, 100, 14, "%"),
    ],
    "Splinter": [
        ("Shard scale", "splinter_shard_scale", 1, 100, 56, "%"),
        ("Full-field color coverage", "splinter_shard_coverage", 1, 100, 78, "%"),
        ("Angular breakup", "splinter_chip_breakup", 0, 100, 60, "%"),
        ("Angular bias", "splinter_angle_bias", -45, 45, 12, "°"),
        ("Rain overprint amount", "splinter_rain_marks", 0, 100, 42, "%"),
        ("Edge softness", "splinter_edge_character", 0, 100, 5, "%"),
    ],
    "Topographic": [
        ("Contour field scale", "topographic_field_scale", 1, 100, 52, "%"),
        ("Contour spacing", "topographic_line_spacing", 1, 100, 48, "%"),
        ("Contour weight", "topographic_line_weight", 1, 100, 26, "%"),
        ("Contour detail", "topographic_detail", 0, 100, 54, "%"),
        ("Color separation", "topographic_contrast", 0, 100, 50, "%"),
    ],
    "Rain Streak": [
        ("Base tone scale", "rain_field_tone_scale", 1, 100, 45, "%"),
        ("Rain mark amount", "rain_mark_amount", 1, 100, 68, "%"),
        ("Rain mark length", "rain_mark_length", 1, 100, 34, "%"),
        ("Rain mark thickness", "rain_mark_thickness", 1, 100, 22, "%"),
        ("Column variation", "rain_column_variation", 0, 100, 42, "%"),
        ("Print wear", "rain_print_wear", 0, 100, 36, "%"),
    ],
    "Brush Stroke": [
        ("Stroke coverage", "brush_stroke_coverage", 1, 100, 58, "%"),
        ("Stroke length", "brush_stroke_length", 1, 100, 62, "%"),
        ("Stroke width", "brush_stroke_width", 1, 100, 48, "%"),
        ("Directional flow", "brush_directional_flow", 0, 100, 24, "%"),
        ("Edge texture", "brush_edge_texture", 0, 100, 50, "%"),
        ("Stroke angle", "brush_angle", -45, 45, 0, "°"),
    ],
}


class CamoFoundry(QMainWindow):
    PREVIEW_SIZE = 640

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camo Foundry")
        self.resize(1220, 820)
        self.settings: Dict = engine.default_settings()
        self.sliders: Dict[str, NamedSlider] = {}
        self.toggles: Dict[str, QCheckBox] = {}
        self.custom_slot = 0
        self._color_syncing = False
        self._loading_settings = False

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.render_preview)

        self._build_ui()
        self._load_settings_to_widgets()
        self.render_preview()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        controls = QScrollArea()
        controls.setWidgetResizable(True)
        controls.setMinimumWidth(430)
        controls.setMaximumWidth(540)
        controls_inner = QWidget()
        self.controls_layout = QVBoxLayout(controls_inner)
        controls.setWidget(controls_inner)
        layout.addWidget(controls)

        preview_side = QVBoxLayout()
        layout.addLayout(preview_side, 1)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedSize(640, 640)
        self.preview_label.setScaledContents(False)
        self.preview_label.setStyleSheet("QLabel { background: #202020; border: 1px solid #555; }")
        preview_side.addWidget(self.preview_label, 0, Qt.AlignCenter)

        btn_row = QHBoxLayout()
        preview_side.addLayout(btn_row)
        self.regen_btn = QPushButton("New Seed")
        self.reset_btn = QPushButton("Reset Defaults")
        self.preview_btn = QPushButton("Refresh Preview")
        self.export_btn = QPushButton("Export 2048×2048")
        btn_row.addWidget(self.regen_btn)
        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.preview_btn)
        btn_row.addWidget(self.export_btn)
        self.regen_btn.clicked.connect(self.randomize_seed)
        self.reset_btn.clicked.connect(self.reset_all_settings)
        self.preview_btn.clicked.connect(self.render_preview)
        self.export_btn.clicked.connect(self.export_image)

        self.status = QLabel("Ready.")
        preview_side.addWidget(self.status)

        self._build_menus()
        self._build_controls()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        save_settings = QAction("Save Settings JSON...", self)
        load_settings = QAction("Load Settings JSON...", self)
        reset_settings = QAction("Reset All Settings to Default", self)
        export = QAction("Export 2048×2048...", self)
        file_menu.addAction(save_settings)
        file_menu.addAction(load_settings)
        file_menu.addAction(reset_settings)
        file_menu.addSeparator()
        file_menu.addAction(export)
        save_settings.triggered.connect(self.save_settings_file)
        load_settings.triggered.connect(self.load_settings_file)
        reset_settings.triggered.connect(self.reset_all_settings)
        export.triggered.connect(self.export_image)

    def _build_controls(self) -> None:
        top = QGroupBox("Pattern")
        form = QFormLayout(top)
        self.pattern_combo = QComboBox()
        self.pattern_combo.addItems(engine.PATTERNS)
        self.palette_combo = QComboBox()
        self.palette_combo.addItems([engine.AUTO_PALETTE, *engine.PALETTES, "Custom Slots"])
        self.palette_combo.setToolTip(
            "Match pattern follows the selected style. Choose a named palette or Custom Slots to keep it across styles."
        )
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_147_483_647)
        form.addRow("Pattern style", self.pattern_combo)
        form.addRow("Color preset", self.palette_combo)
        form.addRow("Seed", self.seed_spin)
        self.controls_layout.addWidget(top)

        self.pattern_combo.currentIndexChanged.connect(self._pattern_changed)
        self.palette_combo.currentTextChanged.connect(self._widget_changed)
        self.seed_spin.valueChanged.connect(self._widget_changed)

        pattern_group = QGroupBox("Pattern Controls")
        pattern_layout = QVBoxLayout(pattern_group)
        self.pattern_stack = QStackedWidget()
        self.pattern_page_index: Dict[str, int] = {}
        for pattern in engine.PATTERNS:
            page = self._build_pattern_page(pattern)
            idx = self.pattern_stack.addWidget(page)
            self.pattern_page_index[pattern] = idx
        pattern_layout.addWidget(self.pattern_stack)
        self.controls_layout.addWidget(pattern_group)

        output = QGroupBox("Output and Finish")
        output_layout = QVBoxLayout(output)
        self.add_slider(output_layout, "Surface texture", "fine_texture", 0, 100, 38)
        self.add_slider(output_layout, "Printed grit", "grit", 0, 100, 8)
        self.add_slider(output_layout, "Color variation", "color_jitter", 0, 100, 5)
        self.add_slider(output_layout, "Seam cleanup", "seam_refinement", 0, 100, 0)
        self.add_toggle(output_layout, "Make seamless tile", "seamless", True)
        self.add_toggle(output_layout, "Texture grain", "texture_grain", True)
        self.add_toggle(output_layout, "Reverse palette order", "invert_palette", False)
        self.add_toggle(output_layout, "Shuffle palette by seed", "shuffle_palette", False)
        self.add_toggle(output_layout, "Live preview", "live_preview", True)
        self.add_toggle(output_layout, "Smooth preview scaling", "smooth_preview", True)
        self.controls_layout.addWidget(output)

        self.controls_layout.addWidget(self._build_color_editor())
        self.controls_layout.addStretch(1)

    def _build_pattern_page(self, pattern: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        for label, key, lo, hi, value, suffix in PATTERN_PANELS.get(pattern, []):
            self.add_slider(layout, label, key, lo, hi, value, suffix)
        if pattern == "Splinter":
            self.add_toggle(layout, "Rain-fleck overprint", "rain_overprint", True)
        layout.addStretch(1)
        return page

    def add_slider(self, parent_layout: QVBoxLayout, label: str, key: str, lo: int, hi: int, value: int, suffix: str = "%") -> None:
        s = NamedSlider(label, key, lo, hi, value, suffix)
        s.slider.valueChanged.connect(self._widget_changed)
        self.sliders[key] = s
        parent_layout.addWidget(s)

    def add_toggle(self, parent_layout: QVBoxLayout, label: str, key: str, value: bool) -> None:
        cb = QCheckBox(label)
        cb.setChecked(value)
        cb.stateChanged.connect(self._widget_changed)
        self.toggles[key] = cb
        parent_layout.addWidget(cb)

    def _build_color_editor(self) -> QWidget:
        group = QGroupBox("Custom Color Slots")
        layout = QVBoxLayout(group)
        intro = QLabel("Pick a custom slot, enable it, then tune RGB or HSV. Use the Custom Slots palette preset to render with these colors.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        row = QHBoxLayout()
        layout.addLayout(row)
        self.slot_combo = QComboBox()
        self.slot_combo.addItems([f"Slot {i+1}" for i in range(6)])
        self.slot_enabled = QCheckBox("Enabled")
        self.color_button = QPushButton("Pick Color")
        row.addWidget(self.slot_combo)
        row.addWidget(self.slot_enabled)
        row.addWidget(self.color_button)

        self.rgb_sliders: Dict[str, NamedSlider] = {}
        for label, key in [("Red", "r"), ("Green", "g"), ("Blue", "b")]:
            sl = NamedSlider(label, key, 0, 255, 128, suffix="")
            sl.slider.valueChanged.connect(self._rgb_changed)
            self.rgb_sliders[key] = sl
            layout.addWidget(sl)

        self.hsv_sliders: Dict[str, NamedSlider] = {}
        for label, key, lo, hi, val, suffix in [("Hue", "h", 0, 359, 120, "°"), ("Saturation", "s", 0, 100, 50, "%"), ("Value", "v", 0, 100, 50, "%")]:
            sl = NamedSlider(label, key, lo, hi, val, suffix=suffix)
            sl.slider.valueChanged.connect(self._hsv_changed)
            self.hsv_sliders[key] = sl
            layout.addWidget(sl)

        self.slot_combo.currentIndexChanged.connect(self._slot_changed)
        self.slot_enabled.stateChanged.connect(self._slot_enabled_changed)
        self.color_button.clicked.connect(self.pick_color)
        return group

    def collect_settings(self) -> Dict:
        s = copy.deepcopy(self.settings)
        s["pattern"] = self.pattern_combo.currentText()
        s["palette"] = self.palette_combo.currentText()
        s["seed"] = int(self.seed_spin.value())
        for key, slider in self.sliders.items():
            s[key] = slider.value()
        for key, cb in self.toggles.items():
            s[key] = bool(cb.isChecked())
        return s

    def _load_settings_to_widgets(self) -> None:
        self._loading_settings = True
        try:
            s = self.settings
            self.pattern_combo.setCurrentText(str(s.get("pattern", "Rain Streak")))
            self.palette_combo.setCurrentText(str(s.get("palette", engine.AUTO_PALETTE)))
            self.seed_spin.setValue(int(s.get("seed", 104729)))
            for key, slider in self.sliders.items():
                slider.setValue(int(s.get(key, slider.value())))
            for key, cb in self.toggles.items():
                cb.setChecked(bool(s.get(key, cb.isChecked())))
            self._sync_pattern_stack()
            self.slot_combo.setCurrentIndex(min(self.custom_slot, self.slot_combo.count() - 1))
            self._load_slot_to_color_widgets()
        finally:
            self._loading_settings = False

    def _sync_pattern_stack(self) -> None:
        pattern = self.pattern_combo.currentText()
        self.pattern_stack.setCurrentIndex(self.pattern_page_index.get(pattern, 0))

    def _pattern_changed(self, *args) -> None:
        self._sync_pattern_stack()
        self._widget_changed()

    def _widget_changed(self, *args) -> None:
        if getattr(self, "_loading_settings", False):
            return
        self.settings = self.collect_settings()
        if self.settings.get("live_preview", True):
            self.preview_timer.start(220)

    def _slot_changed(self, idx: int) -> None:
        self.custom_slot = int(idx)
        self._load_slot_to_color_widgets()

    def _slot_enabled_changed(self, *args) -> None:
        if self._color_syncing or getattr(self, "_loading_settings", False):
            return
        self.settings.setdefault("custom_enabled", [True] * 6)[self.custom_slot] = self.slot_enabled.isChecked()
        self._widget_changed()

    def _load_slot_to_color_widgets(self) -> None:
        self._color_syncing = True
        colors = self.settings.setdefault("custom_colors", engine.DEFAULT_CUSTOM_COLORS.copy())
        enabled = self.settings.setdefault("custom_enabled", [True] * 6)
        c = tuple(colors[self.custom_slot])
        self.slot_enabled.setChecked(bool(enabled[self.custom_slot]))
        self.rgb_sliders["r"].setValue(c[0])
        self.rgb_sliders["g"].setValue(c[1])
        self.rgb_sliders["b"].setValue(c[2])
        import colorsys
        h, s, v = colorsys.rgb_to_hsv(c[0] / 255, c[1] / 255, c[2] / 255)
        self.hsv_sliders["h"].setValue(int(round(h * 359)))
        self.hsv_sliders["s"].setValue(int(round(s * 100)))
        self.hsv_sliders["v"].setValue(int(round(v * 100)))
        self._update_color_button(c)
        self._color_syncing = False

    def _set_current_color(self, c: Tuple[int, int, int], sync_hsv: bool = True, sync_rgb: bool = True) -> None:
        self.settings.setdefault("custom_colors", engine.DEFAULT_CUSTOM_COLORS.copy())[self.custom_slot] = tuple(int(x) for x in c)
        self._color_syncing = True
        if sync_rgb:
            self.rgb_sliders["r"].setValue(c[0])
            self.rgb_sliders["g"].setValue(c[1])
            self.rgb_sliders["b"].setValue(c[2])
        if sync_hsv:
            import colorsys
            h, s, v = colorsys.rgb_to_hsv(c[0] / 255, c[1] / 255, c[2] / 255)
            self.hsv_sliders["h"].setValue(int(round(h * 359)))
            self.hsv_sliders["s"].setValue(int(round(s * 100)))
            self.hsv_sliders["v"].setValue(int(round(v * 100)))
        self._update_color_button(c)
        self._color_syncing = False
        self._widget_changed()

    def _rgb_changed(self, *args) -> None:
        if self._color_syncing:
            return
        c = (self.rgb_sliders["r"].value(), self.rgb_sliders["g"].value(), self.rgb_sliders["b"].value())
        self._set_current_color(c, sync_hsv=True, sync_rgb=False)

    def _hsv_changed(self, *args) -> None:
        if self._color_syncing:
            return
        import colorsys
        h = self.hsv_sliders["h"].value() / 359.0
        s = self.hsv_sliders["s"].value() / 100.0
        v = self.hsv_sliders["v"].value() / 100.0
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        c = (int(r * 255), int(g * 255), int(b * 255))
        self._set_current_color(c, sync_hsv=False, sync_rgb=True)

    def _update_color_button(self, c: Tuple[int, int, int]) -> None:
        self.color_button.setStyleSheet(f"QPushButton {{ background: rgb({c[0]}, {c[1]}, {c[2]}); }}")

    def pick_color(self) -> None:
        from PySide6.QtGui import QColor
        c = self.settings.get("custom_colors", engine.DEFAULT_CUSTOM_COLORS.copy())[self.custom_slot]
        q = QColorDialog.getColor(QColor(c[0], c[1], c[2]), self, "Pick Custom Color")
        if q.isValid():
            self._set_current_color((q.red(), q.green(), q.blue()))

    def reset_all_settings(self) -> None:
        self.preview_timer.stop()
        self.custom_slot = 0
        self.settings = engine.default_settings()
        self._load_settings_to_widgets()
        self.render_preview()
        self.status.setText("Reset all settings to defaults.")

    def randomize_seed(self) -> None:
        self.seed_spin.setValue(random.randint(0, 2_147_483_647))
        self.render_preview()

    def render_preview(self) -> None:
        self.preview_timer.stop()
        try:
            self.settings = self.collect_settings()
            img = engine.generate_camo(self.settings, size=self.PREVIEW_SIZE)
            rgb = img.convert("RGB")
            data = rgb.tobytes("raw", "RGB")
            qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg)
            target_side = min(self.preview_label.width(), self.preview_label.height())
            target_size = self.preview_label.size()
            target_size.setWidth(target_side)
            target_size.setHeight(target_side)
            transform = Qt.SmoothTransformation if self.settings.get("smooth_preview", True) else Qt.FastTransformation
            pix = pix.scaled(target_size, Qt.KeepAspectRatio, transform)
            self.preview_label.setPixmap(pix)
            self.status.setText(f"Preview: {self.settings['pattern']} / {engine.palette_name(self.settings)} / seed {self.settings['seed']}")
        except Exception as e:
            self.status.setText(f"Preview failed: {e}")

    def export_image(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export 2048×2048 camo", "camo_2048.png", "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)")
        if not path:
            return
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.settings = self.collect_settings()
            engine.save_camo(path, self.settings, size=2048)
            self.status.setText(f"Exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def save_settings_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", "camo_settings.json", "JSON (*.json)")
        if not path:
            return
        self.settings = self.collect_settings()
        Path(path).write_text(json.dumps(self.settings, indent=2), encoding="utf-8")
        self.status.setText(f"Saved settings: {path}")

    def load_settings_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "JSON (*.json)")
        if not path:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        s = engine.default_settings()
        s.update(data)
        self.settings = s
        self._load_settings_to_widgets()
        self.render_preview()
        self.status.setText(f"Loaded settings: {path}")


def main() -> None:
    app = QApplication(sys.argv)
    w = CamoFoundry()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
