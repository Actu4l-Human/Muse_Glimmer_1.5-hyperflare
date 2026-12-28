#!/usr/bin/env python3
"""Prepare private, synthetic invoice and GTK application screenshot for the qualification set.

Run with an isolated display (e.g. xvfb-run -a). Requires PyGObject GTK3 and ReportLab only at preparation.
No existing window, customer document or desktop pixels are read. The public blank form is pinned separately.
"""
import argparse
from pathlib import Path
import os


def invoice(path):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import letter
    c = Canvas(str(path), pagesize=letter, invariant=1)
    for number, (order, rows) in enumerate((('PA-107', [('JX-32', 7, 18), ('BD-17', 8, 32)]),
                                             ('PA-109', [('BD-17', 5, 32), ('QX-42', 3, 67)]),
                                             ('Adjustment', [('BD-17', -2, 32)])), 1):
        c.setFillColorRGB(.09, .22, .42)
        c.rect(36, 679, 540, 75, stroke=0, fill=1)
        c.setFillColorRGB(1, 1, 1)
        c.setFont('Helvetica-Bold', 23)
        c.drawString(54, 713, 'NORTH PORT  /  INVOICE  70245')
        c.setFillColorRGB(.12, .12, .16)
        c.setFont('Helvetica-Bold', 18)
        c.drawString(56, 624, order)
        for i, row in enumerate([('Item', 'Units', 'Price USD', 'Line USD'), *[(*r, r[1]*r[2]) for r in rows]]):
            y = 560 - 39*i
            c.setFont('Helvetica-Bold' if not i else 'Helvetica', 17)
            for x, value in zip((60, 197, 327, 450), row):
                c.drawString(x, y, str(value))
            c.line(56, y-10, 556, y-10)
        c.setFont('Helvetica', 14)
        c.drawString(55, 65, 'Amounts in USD. Adjustments are credits. No other fees or tax.')
        c.drawRightString(557, 37, f'{number} / 3')
        c.showPage()
    c.save()


def screenshot(path):
    import gi
    gi.require_version('Gtk', '3.0')
    from gi.repository import Gtk
    window = Gtk.OffscreenWindow()
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
    box.set_border_width(20)
    window.add(box)
    for text in ('QA / Очередь проверок', 'Сборка: RU-4827', 'Успешно: 128', 'Ошибки: 3', 'Повторы: 12'):
        label = Gtk.Label(xalign=0)
        label.set_markup('<span font_desc="DejaVu Sans Mono 18">' + text + '</span>')
        box.add(label)
    window.show_all()
    while Gtk.events_pending():
        Gtk.main_iteration()
    window.get_pixbuf().savev(str(path), 'png', [], [])
    window.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, make in [('invoice.pdf', invoice), ('queue.png', screenshot)]:
        target = args.directory / name
        if target.exists() or target.is_symlink():
            parser.error('use a fresh output directory')
        make(target)
