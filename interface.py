import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from appi import run


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.selected_file = None
        self.result = None
        self.canvas = None


        self.showMaximized()

        self.build_ui()
        self.apply_styles()

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(320)

        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(24, 24, 24, 24)
        sidebar_layout.setSpacing(16)

        self.info_icon = QLabel("ⓘ")
        self.info_icon.setObjectName("infoIcon")

        self.status_label = QLabel(
            "Для начала работы программы,\n"
            "загрузите файл с исходными\n"
            "данными"
        )
        self.status_label.setObjectName("sideText")
        self.status_label.setWordWrap(True)

        sidebar_layout.addWidget(self.info_icon)
        sidebar_layout.addWidget(self.status_label)
        sidebar_layout.addStretch()

        self.open_button = QPushButton("Выберите файл")
        self.open_button.setObjectName("primaryButton")
        self.open_button.clicked.connect(self.choose_file)

        sidebar_layout.addWidget(self.open_button)

        self.right_area = QFrame()
        self.right_area.setObjectName("rightArea")

        right_layout = QVBoxLayout(self.right_area)
        right_layout.setContentsMargins(24, 24, 24, 24)
        right_layout.setSpacing(16)

        self.title_label = QLabel("")
        self.title_label.setObjectName("titleLabel")
        right_layout.addWidget(self.title_label)

        self.stack = QStackedWidget()

        self.empty_label = QLabel(
            "ⓘ\n\nЗдесь появятся результаты\nработы программы"
        )
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setObjectName("emptyLabel")

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setObjectName("scrollArea")

        self.stack.addWidget(self.empty_label)
        self.stack.addWidget(self.scroll_area)

        right_layout.addWidget(self.stack, stretch=1)

        bottom_bar = QFrame()
        bottom_bar.setObjectName("bottomBar")

        bottom_layout = QHBoxLayout(bottom_bar)
        bottom_layout.setContentsMargins(0, 16, 0, 0)
        bottom_layout.addStretch()

        self.save_button = QPushButton("Сохранить")
        self.save_button.setObjectName("saveButton")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_result)

        bottom_layout.addWidget(self.save_button)

        right_layout.addWidget(bottom_bar)

        main_layout.addWidget(self.sidebar)
        main_layout.addWidget(self.right_area, stretch=1)

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background: #ffffff;
            }

            QFrame#sidebar {
                background: #f7f7f7;
                border-right: 1px solid #e0e0e0;
            }

            QFrame#rightArea {
                background: #ffffff;
            }

            QLabel#infoIcon {
                color: #1683c7;
                font-size: 18px;
                font-weight: 700;
            }

            QLabel#sideText {
                color: #4f4f4f;
                font-size: 16px;
                line-height: 1.3;
            }

            QLabel#titleLabel {
                color: #5b5b5b;
                font-size: 24px;
                font-weight: 700;
            }

            QLabel#emptyLabel {
                color: #555555;
                font-size: 24px;
                font-weight: 500;
            }

            QScrollArea#scrollArea {
                border: none;
                background: #ffffff;
            }

            QPushButton#primaryButton,
            QPushButton#saveButton {
                background: #0b83e6;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 16px 24px;
                font-size: 22px;
                font-weight: 600;
            }

            QPushButton#primaryButton:hover,
            QPushButton#saveButton:hover {
                background: #0874cc;
            }

            QPushButton#primaryButton:pressed,
            QPushButton#saveButton:pressed {
                background: #0668b8;
            }

            QPushButton#saveButton:disabled {
                background: #d8d8d8;
                color: white;
            }
        """)

    def choose_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите CSV-файл",
            "",
            "CSV files (*.csv)"
        )

        if not file_path:
            return

        self.selected_file = Path(file_path)
        self.open_button.setText(self.selected_file.name)
        self.status_label.setText("Файл загружен.\nВыполняется обработка...")
        self.title_label.setText("")
        self.save_button.setEnabled(False)

        QApplication.processEvents()

        try:
            self.result = run(self.selected_file)
        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка",
                f"Не удалось обработать файл:\n{error}"
            )
            self.status_label.setText(
                "Ошибка обработки файла.\n"
                "Проверьте данные и модели."
            )
            self.open_button.setText("Выберите файл")
            return

        self.show_result()

    def show_result(self):
        state = self.result["state"]
        fault = self.result["fault_label"]
        confidence = self.result["confidence"]

        self.status_label.setText(f"Неисправность: {fault}")

        self.title_label.setText("Вывод")

        if self.canvas is not None:
            old_widget = self.scroll_area.takeWidget()
            if old_widget is not None:
                old_widget.deleteLater()

        fig = self.result["figure"]
        self.canvas = FigureCanvas(fig)
        self.scroll_area.setWidget(self.canvas)

        self.stack.setCurrentWidget(self.scroll_area)
        self.save_button.setEnabled(True)

    def save_result(self):
        if not self.result:
            return

        default_name = f"diagnose_{self.selected_file.stem}.png"

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результат",
            default_name,
            "PNG image (*.png)"
        )

        if not save_path:
            return

        self.result["figure"].savefig(
            save_path,
            dpi=180,
            bbox_inches="tight"
        )

        QMessageBox.information(
            self,
            "Готово",
            "Результат сохранён."
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())