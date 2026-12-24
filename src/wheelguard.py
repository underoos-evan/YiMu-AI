from PySide6.QtCore import QObject, QEvent, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QAbstractSpinBox,
    QSlider,
    QDial,
    QLineEdit,
    QScrollArea,
    QApplication,
)


class WheelGuard(QObject):
    armed = None

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind not in (QEvent.Wheel, QEvent.MouseButtonPress, QEvent.FocusOut, QEvent.Show):
            return False
        if isinstance(obj, QLineEdit) and isinstance(
            obj.parentWidget(), (QAbstractSpinBox, QComboBox)
        ):
            obj = obj.parentWidget()
        control = isinstance(obj, (QComboBox, QAbstractSpinBox, QSlider, QDial))
        if kind == QEvent.MouseButtonPress and control:
            self.armed = obj if control and event.button() == Qt.LeftButton else None
        elif control:
            if kind == QEvent.Show:
                obj.setFocusPolicy(Qt.StrongFocus)
            elif kind == QEvent.FocusOut and obj is self.armed:
                self.armed = None
            elif kind == QEvent.Wheel and (obj is not self.armed or not obj.hasFocus()):
                parent = obj.parentWidget()
                while parent is not None and not isinstance(parent, QScrollArea):
                    parent = parent.parentWidget()
                if parent is not None:
                    QApplication.sendEvent(parent.viewport(), event)
                    event.accept()
                else:
                    event.ignore()
                return True
        return False
