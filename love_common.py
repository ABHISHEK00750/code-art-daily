"""Shared parts of the "I love you" scenes: 222 languages, multilingual text, letter grid,
3D point rendering, captions, HUD, glow, video export and the window loop.

Each scene (blossom_tree.py, lotus_pond.py, rose.py) subclasses Stage and implements draw().
"""
from __future__ import annotations

import argparse
import keyword
import re
import sys
import ctypes
import math
import os
import unicodedata
from pathlib import Path

import numpy as np
import pygame


FPS = 60
CAPTION_SECONDS = 1.6
VIDEO_FOLDER = "video"
USERNAME = "abhi"
CHAR_SIZE = 8
LINE_HEIGHT = 0.95
CAPTION_COLOR, CAPTION_DIM = (255, 214, 226), (178, 160, 172)
HUD_COLOR, HUD_DIM = (190, 190, 190), (130, 130, 130)
DUST_COLOR = (255, 206, 140)
TAU = math.tau


# ---------------------------------------------------------------- languages
LANGUAGES = (
    ("English", "I love you"), ("Spanish", "Te amo"), ("French", "Je t'aime"),
    ("German", "Ich liebe dich"), ("Italian", "Ti amo"), ("Portuguese", "Eu te amo"),
    ("Dutch", "Ik hou van jou"), ("Swedish", "Jag älskar dig"), ("Norwegian", "Jeg elsker deg"),
    ("Danish", "Jeg elsker dig"), ("Icelandic", "Ég elska þig"), ("Faroese", "Eg elski teg"),
    ("Finnish", "Minä rakastan sinua"), ("Estonian", "Ma armastan sind"), ("Hungarian", "Szeretlek"),
    ("Polish", "Kocham cię"), ("Czech", "Miluji tě"), ("Slovak", "Ľúbim ťa"),
    ("Slovenian", "Ljubim te"), ("Croatian", "Volim te"), ("Serbian", "Волим те"),
    ("Bosnian", "Volim te"), ("Macedonian", "Те сакам"), ("Bulgarian", "Обичам те"),
    ("Russian", "Я тебя люблю"), ("Ukrainian", "Я тебе кохаю"), ("Belarusian", "Я цябе кахаю"),
    ("Lithuanian", "Aš tave myliu"), ("Latvian", "Es tevi mīlu"), ("Romanian", "Te iubesc"),
    ("Albanian", "Të dua"), ("Greek", "Σ' αγαπώ"), ("Turkish", "Seni seviyorum"),
    ("Azerbaijani", "Səni sevirəm"), ("Kazakh", "Мен сені сүйемін"), ("Uzbek", "Men seni sevaman"),
    ("Kyrgyz", "Мен сени сүйөм"), ("Turkmen", "Men seni söýýärin"), ("Tatar", "Мин сине яратам"),
    ("Bashkir", "Мин һине яратам"), ("Chuvash", "Эпĕ сана юрататăп"), ("Mongolian", "Би чамд хайртай"),
    ("Georgian", "მიყვარხარ"), ("Armenian", "Ես քեզ սիրում եմ"), ("Arabic", "أحبك"),
    ("Persian", "دوستت دارم"), ("Urdu", "میں تم سے محبت کرتا ہوں"), ("Pashto", "زه تا سره مینه لرم"),
    ("Kurdish (Sorani)", "خۆشم دەوێیت"), ("Kurdish (Kurmanji)", "Ez ji te hez dikim"),
    ("Hebrew", "אני אוהב אותך"), ("Yiddish", "איך האב דיך ליב"),
    ("Hindi", "मैं तुमसे प्यार करता हूँ"), ("Bengali", "আমি তোমাকে ভালোবাসি"),
    ("Punjabi", "ਮੈਂ ਤੈਨੂੰ ਪਿਆਰ ਕਰਦਾ ਹਾਂ"), ("Gujarati", "હું તને પ્રેમ કરું છું"),
    ("Marathi", "मी तुझ्यावर प्रेम करतो"), ("Tamil", "நான் உன்னை காதலிக்கிறேன்"),
    ("Telugu", "నేను నిన్ను ప్రేమిస్తున్నాను"), ("Kannada", "ನಾನು ನಿನ್ನನ್ನು ಪ್ರೀತಿಸುತ್ತೇನೆ"),
    ("Malayalam", "ഞാൻ നിന്നെ സ്നേഹിക്കുന്നു"), ("Odia", "ମୁଁ ତୁମକୁ ଭଲ ପାଏ"),
    ("Assamese", "মই তোমাক ভাল পাওঁ"), ("Nepali", "म तिमीलाई माया गर्छु"), ("Sinhala", "මම ඔයාට ආදරෙයි"),
    ("Sanskrit", "त्वयि स्निह्यामि"), ("Konkani", "हांव तुजेर मोग करता"),
    ("Maithili", "हम अहाँसँ प्रेम करैत छी"), ("Bhojpuri", "हम तोहसे प्यार करेलीं"),
    ("Manipuri", "ঐ নংবু নুংশি"), ("Sindhi", "مان توسان پيار ڪريان ٿو"),
    ("Chinese (Mandarin)", "我爱你"), ("Cantonese", "我愛你"), ("Japanese", "愛してる"),
    ("Korean", "사랑해"), ("Vietnamese", "Anh yêu em"), ("Thai", "ฉันรักคุณ"),
    ("Lao", "ຂ້ອຍຮັກເຈົ້າ"), ("Khmer", "ខ្ញុំស្រលាញ់អ្នក"), ("Burmese", "ချစ်တယ်"),
    ("Tibetan", "ང་ཁྱེད་རང་ལ་དགའ་པོ་ཡོད།"), ("Indonesian", "Aku cinta kamu"),
    ("Malay", "Saya cintakan awak"), ("Tagalog", "Mahal kita"), ("Cebuano", "Gihigugma tika"),
    ("Ilocano", "Ay-ayaten ka"), ("Hiligaynon", "Palangga ta ka"), ("Javanese", "Aku tresna marang kowe"),
    ("Sundanese", "Abdi bogoh ka anjeun"), ("Waray", "Hinigugma ta ikaw"),
    ("Kapampangan", "Kaluguran daka"), ("Bikol", "Namumutan ta ka"), ("Pangasinan", "Inaro taka"),
    ("Tetum", "Hau hadomi o"), ("Malagasy", "Tiako ianao"), ("Hawaiian", "Aloha au iā ʻoe"),
    ("Māori", "Kei te aroha au ki a koe"), ("Samoan", "Ou te alofa ia te oe"), ("Tongan", "ʻOfa atu"),
    ("Fijian", "Au domoni iko"), ("Tahitian", "Ua here au ia oe"), ("Chamorro", "Hu guaiya hao"),
    ("Kiribati", "I tangiriko"), ("Swahili", "Nakupenda"), ("Amharic", "እወድሃለሁ"),
    ("Somali", "Waan ku jeclahay"), ("Oromo", "Sin jaalladha"), ("Yoruba", "Mo nífẹ̀ẹ́ rẹ"),
    ("Igbo", "A hụrụ m gị n'anya"), ("Hausa", "Ina son ki"), ("Zulu", "Ngiyakuthanda"),
    ("Xhosa", "Ndiyakuthanda"), ("Afrikaans", "Ek is lief vir jou"), ("Sesotho", "Ke a o rata"),
    ("Setswana", "Ke a go rata"), ("Shona", "Ndinokuda"), ("Kinyarwanda", "Ndagukunda"),
    ("Kirundi", "Ndagukunda"), ("Luganda", "Nkwagala"), ("Lingala", "Nalingi yo"),
    ("Wolof", "Dama la nob"), ("Twi", "Me dɔ wo"), ("Ewe", "Melɔ̃ wò"), ("Fula", "Mi yidi ma"),
    ("Chichewa", "Ndimakukonda"), ("Bemba", "Ndakutemwa"), ("Tsonga", "Ndza ku rhandza"),
    ("Venda", "Ndi a ni funa"), ("Swati", "Ngiyakutsandza"), ("Ndebele", "Ngiyakuthanda"),
    ("Kikuyu", "Nĩngwendete"), ("Luo", "Aheri"), ("Sango", "Mbi yé mo"), ("Kongo", "Mono ke zola nge"),
    ("Bambara", "N b'i fɛ"), ("Fon", "Un yí wan nú we"), ("Northern Sotho", "Ke a go rata"),
    ("Haitian Creole", "Mwen renmen ou"), ("Jamaican Patois", "Mi love yuh"),
    ("Tok Pisin", "Mi laikim yu"), ("Bislama", "Mi lavem yu"), ("Esperanto", "Mi amas vin"),
    ("Latin", "Te amo"), ("Irish", "Tá grá agam duit"), ("Scottish Gaelic", "Tha gaol agam ort"),
    ("Welsh", "Rwy'n dy garu di"), ("Breton", "Da garout a ran"), ("Cornish", "My a'th kar"),
    ("Manx", "Ta graih aym ort"), ("Basque", "Maite zaitut"), ("Catalan", "T'estimo"),
    ("Galician", "Quérote"), ("Occitan", "T'aimi"), ("Corsican", "Ti tengu caru"),
    ("Sardinian", "Deo t'amo"), ("Sicilian", "Ti vogghiu beni"), ("Neapolitan", "Te voglio bene"),
    ("Venetian", "Te vojo ben"), ("Friulian", "Ti vuei ben"), ("Romansh", "Jau t'amel"),
    ("Luxembourgish", "Ech hunn dech gär"), ("West Frisian", "Ik hâld fan dy"),
    ("Alsatian", "Ich hab di gära"), ("Swiss German", "Ich liebä di"), ("Bavarian", "I mog di"),
    ("Low German", "Ik heff di leev"), ("Limburgish", "Ich hoa dich leef"), ("Walloon", "Dji t'inme"),
    ("Asturian", "Quiérote"), ("Aragonese", "T'aimo"), ("Ladino", "Te kero"), ("Maltese", "Inħobbok"),
    ("Upper Sorbian", "Lubuju će"), ("Kashubian", "Kòchóm cë"), ("Rusyn", "Я тя люблю"),
    ("Northern Sámi", "Mun ráhkistan du"), ("Greenlandic", "Asavakkit"), ("Inuktitut", "ᓇᒡᓕᒋᕙᒋᑦ"),
    ("Cherokee", "ᎬᎨᏳᎢ"), ("Navajo", "Ayóó ánííníshní"), ("Lakota", "Tečhíȟila"),
    ("Ojibwe", "Gizaagi'in"), ("Cree", "Kisâkihitin"), ("Mohawk", "Konnorónhkwa"),
    ("Quechua", "Munakuyki"), ("Aymara", "Munsmawa"), ("Guaraní", "Rohayhu"),
    ("Nahuatl", "Nimitztlazohtla"), ("Yucatec Maya", "In k'áat ech"), ("Papiamento", "Mi ta stimabo"),
    ("Sranan Tongo", "Mi lobi yu"), ("Cape Verdean Creole", "N ta amabu"),
    ("Mauritian Creole", "Mo kontan twa"), ("Seychellois Creole", "Mon kontan ou"),
    ("Hmong", "Kuv hlub koj"), ("Uyghur", "مەن سىزنى ياخشى كۆرىمەن"), ("Tajik", "Ман туро дӯст медорам"),
    ("Ossetian", "Æз дæ уарзын"), ("Chechen", "Со хьо еза"), ("Sakha", "Мин эйигин таптыыбын"),
    ("Buryat", "Би шамда дуратайб"), ("Karakalpak", "Men seni súyemen"),
    ("Crimean Tatar", "Men seni sevem"), ("Gagauz", "Seni severim"), ("Udmurt", "Мон тонэ яратӥсько"),
    ("Mari", "Мый тыйым йӧратем"), ("Komi", "Ме радейта тэнӧ"), ("Erzya", "Мон вечкан тонь"),
    ("Karelian", "Minä suvaičen sinuu"), ("Scots", "A loue ye"), ("Old English", "Ic lufie þē"),
    ("Taiwanese Hokkien", "Guá ài lí"), ("Zhuang", "Gou gyaez mwngz"), ("Romani", "Me kamav tut"),
    ("Mizo", "Ka hmangaih che"), ("Khasi", "Nga ieit ia phi"), ("Interlingua", "Io te ama"),
    ("Ido", "Me amas tu"), ("Lojban", "mi do prami"), ("Toki Pona", "mi olin e sina"),
    ("Sindarin (Elvish)", "Gerich veleth nín"), ("Klingon", "qamuSHa'"),
)


# ---------------------------------------------------------------- multilingual text
SCRIPT_PREFIXES = (
    ("DEVANAGARI", "Deva"), ("BENGALI", "Beng"), ("GURMUKHI", "Guru"), ("GUJARATI", "Gujr"),
    ("ORIYA", "Orya"), ("TAMIL", "Taml"), ("TELUGU", "Telu"), ("KANNADA", "Knda"),
    ("MALAYALAM", "Mlym"), ("SINHALA", "Sinh"), ("THAI", "Thai"), ("LAO", "Laoo"),
    ("KHMER", "Khmr"), ("MYANMAR", "Mymr"), ("TIBETAN", "Tibt"), ("HIRAGANA", "Hira"),
    ("KATAKANA", "Hira"), ("CJK", "Hani"), ("HANGUL", "Hang"), ("GEORGIAN", "Geor"),
    ("ARMENIAN", "Armn"), ("ETHIOPIC", "Ethi"), ("CHEROKEE", "Cher"), ("CANADIAN", "Cans"),
    ("ARABIC", "Arab"), ("HEBREW", "Hebr"), ("CYRILLIC", "Cyrl"), ("GREEK", "Grek"),
)
LATIN_FONTS = ("seguisb.ttf", "segoeui.ttf", "arial.ttf")
SCRIPT_FONTS = {
    "Deva": ("Nirmala.ttc",), "Beng": ("Nirmala.ttc",), "Guru": ("Nirmala.ttc",),
    "Gujr": ("Nirmala.ttc",), "Orya": ("Nirmala.ttc",), "Taml": ("Nirmala.ttc",),
    "Telu": ("Nirmala.ttc",), "Knda": ("Nirmala.ttc",), "Mlym": ("Nirmala.ttc",),
    "Sinh": ("Nirmala.ttc",), "Thai": ("LeelawUI.ttf",), "Laoo": ("LeelawUI.ttf",),
    "Khmr": ("LeelawUI.ttf",), "Mymr": ("mmrtext.ttf",), "Tibt": ("himalaya.ttf",),
    "Hira": ("YuGothM.ttc", "msgothic.ttc"), "Hani": ("msyh.ttc", "simsun.ttc"),
    "Hang": ("malgun.ttf",), "Geor": ("seguisb.ttf", "sylfaen.ttf"), "Armn": ("seguisb.ttf", "sylfaen.ttf"),
    "Ethi": ("ebrima.ttf",), "Cher": ("gadugi.ttf",), "Cans": ("gadugi.ttf",),
    "Arab": ("segoeui.ttf", "arial.ttf"), "Hebr": ("seguisb.ttf", "segoeui.ttf", "arial.ttf"),
}
RTL_SCRIPTS = {"Arab", "Hebr"}
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


def detect_script(text: str) -> str:
    found = "Latn"
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        for prefix, tag in SCRIPT_PREFIXES:
            if name.startswith(prefix):
                if tag == "Hira":
                    return tag              # kana decides Japanese even with kanji around
                found = tag
                break
    return found


class TextMaker:
    """Renders any of the phrases with a font that has its glyphs, shaped and in the right direction."""

    def __init__(self):
        self.fonts: dict = {}
        self.ttf = None
        try:
            lib = ctypes.CDLL(str(Path(pygame.__file__).parent / "SDL2_ttf.dll"))
            lib.TTF_SetDirection.argtypes = [ctypes.c_int]
            self.ttf = lib
        except (OSError, AttributeError):
            pass

    def _direction(self, rtl: bool) -> None:
        if self.ttf is not None:
            self.ttf.TTF_SetDirection(5 if rtl else 4)   # HB_DIRECTION_RTL / LTR

    def font(self, file: str, size: int, script: str) -> pygame.font.Font | None:
        key = (file, size, script)
        if key not in self.fonts:
            path = FONT_DIR / file
            if path.exists():
                self._direction(script in RTL_SCRIPTS)
                f = pygame.font.Font(str(path), size)
                if hasattr(f, "set_script"):
                    f.set_script(script if script != "Hira" else "Hira")
                self._direction(False)
            else:
                f = None
            self.fonts[key] = f
        return self.fonts[key]

    def pick(self, text: str) -> tuple[str, str] | None:
        """(font file, script) that covers every letter of text, or None."""
        script = detect_script(text)
        if script in RTL_SCRIPTS and self.ttf is None:
            return None
        letters = "".join(ch for ch in text if unicodedata.category(ch)[0] in "LN")
        for file in SCRIPT_FONTS.get(script, LATIN_FONTS):
            f = self.font(file, 24, script)
            if f is not None and all(m is not None for m in f.metrics(letters)):
                return file, script
        return None

    def render(self, text: str, spec: tuple[str, str], size: int, color) -> pygame.Surface:
        file, script = spec
        f = self.font(file, max(6, size), script)
        self._direction(script in RTL_SCRIPTS)
        surf = f.render(text, True, color)
        self._direction(False)
        return surf.convert_alpha()

    def latin(self, size: int, file: str = "seguisb.ttf") -> pygame.font.Font:
        f = self.font(file, size, "Latn")
        return f if f is not None else pygame.font.Font(None, size)



# ---------------------------------------------------------------- math helpers
def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(t)
    if a.ndim == 0 and b.ndim == 0 and t.ndim == 0:      # plain numbers stay a scalar (float() works)
        return a + (b - a) * t
    return a + (b - a) * t[..., None]


def normalize(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- letter grid
class LetterGrid:
    """Screen split into character cells; paints a colour per cell as letters of `text`."""

    def __init__(self, width: int, height: int, k: float, texts: dict[str, str], fill: float = 0.38,
                 char_size: float = CHAR_SIZE):
        size = max(5, round(char_size * k))
        font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace", bold=True), size)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.cols = math.ceil(width / self.cell_w)
        self.rows = math.ceil(height / self.cell_h)
        chars = sorted(set("".join(texts.values()) + " "))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            self.atlas[i] = np.rint(255 * (fill + (1 - fill) * ink)).astype(np.uint32) * 0x010101
        rows, cols = np.indices((self.rows, self.cols))
        self.patterns = {}
        for i, (name, text) in enumerate(texts.items()):
            ids = np.array([chars.index(c) for c in text])
            self.patterns[name] = ids[(cols + (5 + 2 * i) * rows) % len(ids)]
        self.surfaces: dict = {}
        # pixel centre of every cell
        self.px = (cols + 0.5) * self.cell_w
        self.py = (rows + 0.5) * self.cell_h

    def cells(self, sx, sy):
        col = np.floor(sx / self.cell_w).astype(np.int64)
        row = np.floor(sy / self.cell_h).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return np.where(inside, row * self.cols + col, 0), inside

    def nearest(self, sx, sy, depth):
        """Index of the nearest point in every cell (-1 where none)."""
        cell, inside = self.cells(sx, sy)
        ids = np.flatnonzero(inside)
        ids = ids[np.argsort(-depth[ids], kind="stable")]       # far first, near written last
        front = np.full(self.rows * self.cols, -1, np.int64)
        front[cell[ids]] = ids
        return front.reshape(self.rows, self.cols)

    def paint(self, canvas: pygame.Surface, chars, color, r0: int = 0, r1: int | None = None,
              hole=None, blend=pygame.BLEND_RGB_MAX) -> None:
        r1 = self.rows if r1 is None else r1
        if r1 <= r0:
            return
        size = (self.cols * self.cell_w, (r1 - r0) * self.cell_h)
        if size not in self.surfaces:
            self.surfaces[size] = pygame.Surface(size, 0, 32)
        mask = self.surfaces[size]
        pixels = self.atlas[chars[r0:r1].T].transpose(0, 2, 1, 3).reshape(size)
        pygame.surfarray.blit_array(mask, pixels)
        tint = pygame.surfarray.make_surface(np.clip(color[r0:r1], 0, 255).astype(np.uint8).transpose(1, 0, 2))
        mask.blit(pygame.transform.scale(tint, size), (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        y = r0 * self.cell_h
        if hole is not None:
            cover = np.where(hole[r0:r1], 0, 255).astype(np.uint8)
            cover = pygame.surfarray.make_surface(np.repeat(cover.T[..., None], 3, axis=2))
            canvas.blit(pygame.transform.scale(cover, size), (0, y), special_flags=pygame.BLEND_RGB_MULT)
        canvas.blit(mask, (0, y), special_flags=blend)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def contact_shade(depth: np.ndarray, radius: int, occlusion: float = 0.6, outline: float = 0.5,
                  edge: tuple[float, float] = (0.06, 0.35), relative: bool = False) -> np.ndarray:
    """Darkening per cell from the depth grid: soft contact shadow in creases and a dark line where
    a nearer surface overlaps a farther one (as in tulip_bouquet.py). `relative` scales the
    thresholds by depth, for scenes that span near and far."""
    far = np.nanmax(np.where(np.isfinite(depth), depth, np.nan)) if np.isfinite(depth).any() else 1.0
    filled = np.where(np.isfinite(depth), depth, far * 1.5 + 1.0)
    padded = np.pad(filled, 1, mode="edge")
    closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
    around = box_blur(box_blur(filled, radius, 1), max(1, radius // 2), 0)
    scale = filled if relative else 1.0
    soft = 1.0 - occlusion * smoothstep(0.02, 0.85, (filled - around) / scale * (8.0 if relative else 1.0))
    line = 1.0 - outline * smoothstep(edge[0], edge[1], (filled - closest) / scale * (8.0 if relative else 1.0))
    return soft * line


def piece_seams(own: np.ndarray, near: np.ndarray, gap: float = 0.0015, first: int = 10) -> np.ndarray:
    """Cells on the edge of a nearer piece (petal) lying over a different one: drawn as a thin dark seam,
    so overlapping petals read as separate petals. `own` holds a piece id per cell (-1 empty)."""
    pad = np.pad(own, 1, mode="edge")
    npad = np.pad(near, 1, mode="edge")
    seam = np.zeros(own.shape, bool)
    for dr, dc in ((0, 1), (2, 1), (1, 0), (1, 2)):
        other = pad[dr:dr + own.shape[0], dc:dc + own.shape[1]]
        closer = npad[dr:dr + own.shape[0], dc:dc + own.shape[1]] < near - gap
        seam |= (other != own) & (other >= first) & (own >= first) & closer
    return seam


def bokeh_layer(size: tuple[int, int], rng, count: int, colors, area=(0.0, 0.0, 1.0, 1.0),
                radius=(10, 50), k: float = 1.0, blur: int = 10) -> pygame.Surface:
    """Soft out-of-focus light discs, as a camera with a wide aperture sees background lights."""
    w, h = size
    layer = pygame.Surface(size)
    for _ in range(count):
        x = rng.uniform(area[0], area[2]) * w
        y = rng.uniform(area[1], area[3]) * h
        c = np.asarray(colors[rng.integers(len(colors))]) * rng.uniform(0.25, 0.7)
        r = rng.uniform(*radius) * k
        pygame.draw.circle(layer, [int(v) for v in c], (int(x), int(y)), max(2, int(r)))
        pygame.draw.circle(layer, [int(v * 1.25) for v in np.minimum(c, 200)], (int(x), int(y)), max(2, int(r)), max(1, int(r * 0.12)))
    small = pygame.transform.smoothscale(layer, (max(1, w // blur), max(1, h // blur)))
    return pygame.transform.smoothscale(small, size)


# ---------------------------------------------------------------- camera
class Camera:
    """Perspective camera orbiting `target`: yaw turns around the vertical, tilt looks down."""

    def __init__(self, center, focal, distance, target=(0.0, 0.0, 0.0)):
        self.center, self.focal, self.distance = center, focal, distance
        self.target = np.asarray(target, np.float64)
        self.set(0.0, 0.0)

    def set(self, yaw: float, tilt: float) -> None:
        cy, sy, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        turn = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        look = np.array([[1, 0, 0], [0, ct, st], [0, -st, ct]])
        self.rot = look @ turn
        self.eye = self.rot.T @ np.array([0.0, 0.0, -self.distance]) + self.target

    def project(self, pos):
        p = (np.asarray(pos) - self.target) @ self.rot.T
        depth = p[..., 2] + self.distance
        scale = self.focal / np.maximum(depth, 1e-3)
        return self.center[0] + p[..., 0] * scale, self.center[1] - p[..., 1] * scale, depth

    def rays(self, sx, sy):
        d = np.stack([(sx - self.center[0]) / self.focal, -(sy - self.center[1]) / self.focal,
                      np.ones_like(sx)], axis=-1)
        return normalize(d @ self.rot)


def shade(pos, nrm, color, eye, light, ambient=0.35, shine=0.15, power=24, translucency=0.0):
    view = normalize(eye - pos)
    facing = np.einsum("ij,ij->i", nrm, view)
    nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
    diffuse = np.maximum(nrm @ light, 0.0)
    back = np.maximum(-(nrm @ light), 0.0) * translucency
    mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(light + view)), 0.0) ** power
    lit = color * (ambient + (1.0 - ambient) * diffuse + back)[:, None]
    return lit + (255.0 * shine * mirror)[:, None]


# ---------------------------------------------------------------- stage
class Stage:
    """Base for a scene: canvas, multilingual text, caption, HUD, glow and drifting dust."""

    INTRO_SECONDS = 8.0
    LOOP_SECONDS = 14.0
    TITLE = "I love you"
    BACKGROUND = (7, 5, 9)

    def __init__(self, width: int, height: int, portrait: bool = False):
        self.size = (width, height)
        self.portrait = portrait
        self.k = min(width, height) / 1080
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.text = TextMaker()
        self.langs = []
        for name, phrase in LANGUAGES:
            spec = self.text.pick(phrase)
            if spec is None:
                print(f"skipped (no font): {name}")
            else:
                self.langs.append((name, phrase, spec))
        self.hud_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                         max(11, round(21 * self.k)))
        self.captions: dict[int, tuple] = {}
        title_size = round((40 if portrait else 24) * self.k)
        self.title = self.text.latin(title_size, "segoeuil.ttf").render(
            f"{self.TITLE}  ·  in {len(self.langs)} languages", True, (214, 182, 194)).convert_alpha()
        self.dust = np.random.default_rng(99).random((70, 4))
        self.dust_sprites = []
        r = max(2, round(4 * self.k))
        for level in (0.35, 0.6, 1.0):
            s = pygame.Surface((2 * r + 1, 2 * r + 1))
            for i in range(r, 0, -1):
                c = [int(v * level * (1 - i / (r + 1)) ** 1.5) for v in DUST_COLOR]
                pygame.draw.circle(s, c, (r, r), i)
            self.dust_sprites.append(s)

    def timing(self, seconds: float) -> tuple[float, float]:
        phase = TAU * (seconds - self.INTRO_SECONDS) / self.LOOP_SECONDS
        t = min(1.0, seconds / self.INTRO_SECONDS) if self.INTRO_SECONDS > 0 else 1.0
        return phase, t

    def draw(self, seconds: float) -> pygame.Surface:
        raise NotImplementedError

    def phrase(self, lang: int, size: int, color) -> pygame.Surface:
        _, phrase, spec = self.langs[lang % len(self.langs)]
        return self.text.render(phrase, spec, max(6, int(size)), tuple(int(c) for c in np.clip(color, 0, 255)))

    def caption_state(self, seconds: float, t: float) -> tuple[int, float]:
        slot = max(0.0, seconds - 0.55 * self.INTRO_SECONDS) / CAPTION_SECONDS
        idx = int(slot) % len(self.langs)
        f = slot % 1.0
        alpha = float(smoothstep(0.0, 0.14, f) * (1 - smoothstep(0.84, 1.0, f)))
        return idx, alpha * float(smoothstep(0.5, 0.7, t))

    SHOW_CAPTION = False   # the "I love you · in N languages" title and the big phrase + language name

    def draw_caption(self, idx: int, alpha: float, y_frac: float | None = None) -> None:
        if not self.SHOW_CAPTION:
            return
        w, h = self.size
        self.canvas.blit(self.title, self.title.get_rect(center=(w / 2, h * (0.10 if self.portrait else 0.045))))
        if alpha <= 0.01:
            return
        if idx not in self.captions:
            name, phrase, spec = self.langs[idx]
            big = self.text.render(phrase, spec, round((54 if self.portrait else 44) * self.k), CAPTION_COLOR)
            small = self.text.latin(round((26 if self.portrait else 20) * self.k), "segoeui.ttf").render(
                f"{name}   ·   {idx + 1} / {len(self.langs)}", True, CAPTION_DIM).convert_alpha()
            self.captions[idx] = (big, small)
        big, small = self.captions[idx]
        y = h * (y_frac if y_frac is not None else (0.84 if self.portrait else 0.885))
        lift = (1 - alpha) * 8 * self.k
        big.set_alpha(int(255 * alpha))
        small.set_alpha(int(255 * alpha))
        self.canvas.blit(big, big.get_rect(center=(w / 2, y + lift)))
        self.canvas.blit(small, small.get_rect(center=(w / 2, y + big.get_height() * 0.5 + 22 * self.k + lift)))

    def draw_hud(self, lines: list[str]) -> None:
        font, margin = self.hud_font, round(44 * self.k)
        line = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, HUD_COLOR)] + [(s, HUD_DIM) for s in lines]
        top = self.size[1] - margin - line * len(rows)
        for i, (s, color) in enumerate(rows):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))

    def draw_glow(self, strength: int = 100) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (max(1, w // 6), max(1, h // 6)))
        small = pygame.transform.smoothscale(small, (max(1, w // 14), max(1, h // 14)))
        small.fill((strength, strength, strength), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_dust(self, phase: float, t: float) -> None:
        turn = phase / TAU
        w, h = self.size
        for x, y, offset, glow in self.dust:
            at = (y + turn * (1 + int(glow * 2))) % 1.0
            px = (x + 0.02 * math.sin(phase + TAU * offset)) * w
            py = (1 - at) * h
            shine = (0.5 + 0.5 * math.sin(3 * phase + TAU * glow)) ** 2 * math.sin(math.pi * at)
            level = int(shine * smoothstep(0.3, 1.0, t) * 3.2)
            if level > 0:
                sprite = self.dust_sprites[min(level, 3) - 1]
                self.canvas.blit(sprite, sprite.get_rect(center=(px, py)), special_flags=pygame.BLEND_RGB_ADD)


# ---------------------------------------------------------------- video export
class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-tune", "animation", "-profile:v", "high",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str, name: str, seconds: float, portrait: bool):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round(seconds * FPS)
        self.index = 0
        folder = Path(__file__).resolve().parent / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        suffix = ("" if mode == "social" else f"_{mode}") + ("_reel" if portrait else "")
        self.path = folder / f"{name}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2, ffmpeg_params=params)

    def step(self, stage: Stage) -> bool:
        canvas = stage.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


# ---------------------------------------------------------------- window loop
def _open_window(width: int, height: int, fullscreen: bool) -> pygame.Surface:
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def _fit(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(240, round(width * fit)), max(240, round(height * fit))


def _present(window: pygame.Surface, canvas: pygame.Surface, size, background) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(background)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


# ---------------------------------------------------------------- 9:16 reel with scrolling code
REEL_SIZE = (1080, 1920)
REEL_SECONDS = 25.0
CODE_SHARE = 0.30
CODE_FONT = 19
CODE_BG, CODE_BAR, CODE_CURSOR = (13, 13, 18), (24, 24, 32), (30, 30, 42)
CODE_COLORS = {"kw": (198, 120, 221), "str": (152, 195, 121), "com": (110, 118, 129),
               "num": (209, 154, 102), "def": (97, 175, 239), "txt": (210, 214, 222), "ln": (80, 86, 98)}
CODE_TOKENS = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*\b)|([A-Za-z_]\w*)|(\s+|.)")


def _code_font(size: int) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font("consolas,jetbrainsmono,couriernew,monospace"), size)


class CodeReel:
    """9:16 reel: the scene on top, its own source code scrolling in an editor panel below."""

    def __init__(self, stage_cls: type[Stage], width: int, height: int, source: Path):
        self.size = (width, height)
        self.code_h = round(height * CODE_SHARE)
        self.art = stage_cls(width, height - self.code_h, True)
        self.canvas = pygame.Surface(self.size, 0, 32)
        k = width / REEL_SIZE[0]
        self.pad, self.header = round(26 * k), round(58 * k)
        lines = source.read_text(encoding="utf-8").splitlines()
        widest = "0" * (min(max(map(len, lines)), 110) + 7)
        size = max(8, round(CODE_FONT * k))
        while size > 8 and _code_font(size).size(widest)[0] > width - 2 * self.pad:
            size -= 1
        self.font = _code_font(size)
        self.line_h = round(self.font.get_linesize() * 1.15)
        self.lines = [self._render(line) for line in lines]
        self.numbers = [self.font.render(f"{i + 1:>4}", True, CODE_COLORS["ln"]) for i in range(len(lines))]
        self.gutter = self.font.size("0000  ")[0]
        self.title = _code_font(max(10, round(22 * k))).render(source.name, True, CODE_COLORS["txt"])
        fade_h = round(70 * k)
        self.fade = pygame.Surface((width, fade_h), pygame.SRCALPHA)
        for y in range(fade_h):
            self.fade.fill((*CODE_BG, round(255 * (y / fade_h) ** 1.5)), (0, y, width, 1))

    def _render(self, line: str) -> pygame.Surface:
        surf = pygame.Surface((max(1, self.font.size(line)[0]), self.line_h), pygame.SRCALPHA)
        x, last = 0, ""
        for m in CODE_TOKENS.finditer(line):
            com, text, num, word, _ = m.groups()
            kind = "com" if com else "str" if text else "num" if num else "txt"
            if word:
                kind = "kw" if keyword.iskeyword(word) else "def" if last in ("def", "class") else \
                       "num" if word.isupper() and len(word) > 1 else "txt"
                last = word
            glyph = self.font.render(m.group(0), True, CODE_COLORS[kind])
            surf.blit(glyph, (x, 0))
            x += glyph.get_width()
        return surf

    def draw(self, seconds: float) -> pygame.Surface:
        width, height = self.size
        canvas = self.canvas
        top = height - self.code_h
        canvas.fill(CODE_BG)
        canvas.blit(self.art.draw(seconds), (0, 0))
        body = top + self.header
        view_h = height - body
        travel = max(0, len(self.lines) * self.line_h - view_h)
        scroll = min(1.0, seconds / REEL_SECONDS) * travel
        first = int(scroll // self.line_h)
        y = body - scroll % self.line_h
        canvas.set_clip((0, body, width, view_h))
        canvas.fill(CODE_CURSOR, (0, body + view_h // 2, width, self.line_h))
        for i in range(first, min(len(self.lines), first + view_h // self.line_h + 2)):
            row = round(y + (i - first) * self.line_h)
            canvas.blit(self.numbers[i], (self.pad, row))
            canvas.blit(self.lines[i], (self.pad + self.gutter, row))
        canvas.set_clip(None)
        canvas.fill(CODE_BAR, (0, top, width, self.header))
        r = max(4, self.header // 8)
        for j, dot in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            pygame.draw.circle(canvas, dot, (self.pad + r + j * 3 * r, top + self.header // 2), r)
        canvas.blit(self.title, self.title.get_rect(center=(width // 2, top + self.header // 2)))
        canvas.blit(self.fade, (0, top - self.fade.get_height()))
        return canvas


# ---------------------------------------------------------------- command line + window
def run(stage_cls: type[Stage], name: str, description: str) -> None:
    """Default: 9:16 Instagram reel (scene on top, code scrolling below, 25 s).
    --landscape gives a plain 16:9 scene without the code panel.

    Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--scale", type=float, default=4 / 3, help="canvas scale (default 4/3 = 2K 1440x2560)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="record the video and exit")
    parser.add_argument("--landscape", action="store_true", help="16:9 scene only, no code panel")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale must be between 0.2 and 4")
    reel = not args.landscape
    base = REEL_SIZE if reel else (1920, 1080)
    width, height = (2 * round(v * args.scale / 2) for v in base)
    source = Path(sys.modules[stage_cls.__module__].__file__).resolve()
    seconds = REEL_SECONDS if reel else stage_cls.INTRO_SECONDS + stage_cls.LOOP_SECONDS

    def make(w: int, h: int):
        return CodeReel(stage_cls, w, h, source) if reel else stage_cls(w, h, False)

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
            exporter = Exporter(args.export, name, seconds, reel)
            try:
                scene = make(width, height)
                while not exporter.step(scene):
                    print(f"\rframe {exporter.index}/{exporter.total}", end="", flush=True)
            except BaseException:
                exporter.cancel()
                raise
            print(f"\nSaved: {exporter.path}")
            return
        _interactive(make, name, width, height, reel, seconds, stage_cls.BACKGROUND)
    finally:
        pygame.quit()


def _interactive(make, name, width, height, reel, seconds_total, background) -> None:
    fullscreen = False
    window = _open_window(width, height, fullscreen)
    title = f"{name}.py"
    pygame.display.set_caption(title)
    scene = make(*_fit(window, width, height))
    export_scene = None
    exporter = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - recording cancelled")
            elif exporter is None:
                if event.key in (pygame.K_F11, pygame.K_f):
                    fullscreen = not fullscreen
                    window = _open_window(width, height, fullscreen)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    try:
                        mode = "social" if event.mod & pygame.KMOD_SHIFT else "lossless"
                        exporter = Exporter(mode, name, seconds_total, reel)
                    except (ImportError, OSError, RuntimeError) as err:
                        print(f"Could not start recording: {err}")
        size = _fit(window, width, height)
        if exporter:
            export_scene = export_scene or make(width, height)
            done = exporter.step(export_scene)
            pygame.display.set_caption(f"{title} - recording {exporter.index}/{exporter.total}")
            if done:
                print(f"Saved: {exporter.path}")
                pygame.display.set_caption(f"{title} - saved {exporter.path.name}")
                exporter = None
            _present(window, export_scene.canvas, size, background)
            clock.tick()
            continue
        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
            if reel and seconds > seconds_total:
                seconds = 0.0                                   # replay the reel like Instagram does
        if scene.size != size:
            scene = make(*size)
        _present(window, scene.draw(seconds), size, background)
