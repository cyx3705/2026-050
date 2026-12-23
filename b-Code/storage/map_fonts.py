"""Shared text shaping resources for offline map lettering."""
import ctypes as c


class MapFonts:
    """Windows GDI+ does text shaping and font fallback, Pillow only encodes PNG."""
    def __init__(self, size=26, bold=True):
        self.dll = c.WinDLL('gdiplus')
        self.token = c.c_void_p()
        self.call('GdiplusStartup', c.byref(self.token), c.byref((c.c_size_t * 4)(1)), None)
        self.fonts = []
        for choices in [('Georgia',), ('Noto Serif SC', 'Source Han Serif SC', 'SimSun')]:
            family, font = c.c_void_p(), c.c_void_p()
            for face in choices:
                if not self.dll.GdipCreateFontFamilyFromName(face, None, c.byref(family)):
                    break
            else:
                raise ValueError('Missing Nomos map typeface')
            self.call('GdipCreateFont', family, c.c_float(size), int(bold), 2, c.byref(font))
            self.fonts.append((family,font,face))
        self.brush = c.c_void_p()
        self.call('GdipCreateSolidFill', 0xffffffff, c.byref(self.brush))

    def call(self, method, *args):
        status = getattr(self.dll, method)(*args)
        if status:
            raise RuntimeError(f'{method} failed: {status}')

    def close(self):
        self.call('GdipDeleteBrush', self.brush)
        for family, font, _ in self.fonts:
            self.call('GdipDeleteFont', font)
            self.call('GdipDeleteFontFamily', family)
        self.dll.GdiplusShutdown(self.token)
