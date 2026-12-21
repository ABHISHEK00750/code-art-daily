"""Day 01 - one galaxy, 100,000 suns.

A spiral galaxy built from a cloud of 100,000 stars. Two logarithmic arms carry the young blue
stars and the pink H-II nurseries, an old yellow bulge glows in the middle, and dark dust lanes
dim the light that passes behind them. Every star orbits at its own speed (the inner ones
faster), the galaxy condenses out of scattered dust in the first seconds, and the camera swings
slowly from edge-on to nearly face-on.

How it is drawn: each frame the stars are projected and splatted into two light buffers - a sharp
full-resolution one for pin-point stars and a small blurred one for the soft unresolved glow - and
both are tone-mapped like a long-exposure photograph.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day01_galaxy.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""

# Single-file version: everything this scene needs is in this one file.
# Needs: pip install pygame numpy   (imageio + imageio-ffmpeg only for --export)
from __future__ import annotations


# ======================================================================
# love_common (shared helpers)
# ======================================================================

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
        sub = "daily" if name.startswith("day") or name in ("xmas_name_tree", "solstice_2026") else "flowers"
        folder = Path(__file__).resolve().parent.parent / VIDEO_FOLDER / sub
        folder.mkdir(parents=True, exist_ok=True)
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
    for stream in (sys.stdout, sys.stderr):     # consoles that can't show every script: don't crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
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


# ======================================================================
# daily_common (shared helpers)
# ======================================================================

import math

import numpy as np
import pygame


TITLE_COLOR = (226, 222, 232)
LINE_COLOR = (255, 244, 232)
DAILY_HUD_COLOR, DAILY_HUD_DIM = (232, 226, 236), (150, 144, 160)


class Scene:
    """Canvas, timing, title, fading lines of text, HUD, glow and vignette."""

    INTRO_SECONDS = 4.0          # the build-up at the start
    LOOP_SECONDS = 21.0          # 4 + 21 = 25 s reel
    TITLE = ""
    DAY = 0
    TAG = ""                     # shown instead of "day NN" when set, e.g. "christmas eve"
    LINES: tuple[str, ...] = ()
    LINE_START = 3.0             # when the first line appears
    LINE_SECONDS = 5.5           # how long each line stays
    TEXT_Y = 0.86                # where the lines sit (fraction of height)
    BACKGROUND = (0, 0, 0)
    SHOW_CAPTION = False         # the title and the fading lines of text (the HUD stays)

    def __init__(self, width: int, height: int, portrait: bool = False):
        self.size = (width, height)
        self.portrait = portrait
        self.k = min(width, height) / 1080
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.text = TextMaker()
        self.hud_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                         max(11, round(21 * self.k)))
        size = round((40 if portrait else 26) * self.k)
        self.title = self.text.latin(size, "segoeuil.ttf").render(self.TITLE, True, TITLE_COLOR).convert_alpha()
        line_font = self.text.latin(round((50 if portrait else 40) * self.k), "segoeuisl.ttf")
        self.lines = [line_font.render(s, True, LINE_COLOR).convert_alpha() for s in self.LINES]
        self._vignette = None

    def timing(self, seconds: float) -> tuple[float, float]:
        """phase: 0..TAU over the loop (negative during the intro); t: 0..1 over the intro."""
        phase = TAU * (seconds - self.INTRO_SECONDS) / self.LOOP_SECONDS
        t = min(1.0, seconds / self.INTRO_SECONDS) if self.INTRO_SECONDS > 0 else 1.0
        return phase, t

    def draw(self, seconds: float) -> pygame.Surface:
        raise NotImplementedError

    # ------------------------------------------------------------ overlays
    def draw_text(self, seconds: float, hud: list[str] | None = None) -> None:
        w, h = self.size
        if not self.SHOW_CAPTION:
            self.draw_hud(hud or [])
            return
        a = float(smoothstep(0.3, 1.6, seconds))
        self.title.set_alpha(int(255 * a))
        self.canvas.blit(self.title, self.title.get_rect(center=(w / 2, h * (0.085 if self.portrait else 0.06))))
        if self.lines:
            slot = (seconds - self.LINE_START) / self.LINE_SECONDS
            if slot >= 0:
                i = min(int(slot), len(self.lines) - 1)
                f = slot - i
                last = i == len(self.lines) - 1
                alpha = float(smoothstep(0.0, 0.15, f) * (1.0 if last else 1 - smoothstep(0.85, 1.0, f)))
                if alpha > 0.01:
                    line = self.lines[i]
                    line.set_alpha(int(255 * alpha))
                    lift = (1 - alpha) * 10 * self.k
                    self.canvas.blit(line, line.get_rect(center=(w / 2, h * self.TEXT_Y + lift)))
        self.draw_hud(hud or [])

    def draw_hud(self, lines: list[str]) -> None:
        font, margin = self.hud_font, round(40 * self.k)
        step = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, DAILY_HUD_COLOR), (self.TAG or f"day {self.DAY:02d}", DAILY_HUD_DIM)] + [(s, DAILY_HUD_DIM) for s in lines]
        top = round(38 * self.k)
        for i, (s, color) in enumerate(rows):
            surf = font.render(s, True, color)
            self.canvas.blit(surf, (self.size[0] - margin - surf.get_width(), top + i * step + round(60 * self.k)))

    def draw_glow(self, strength: int = 100) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (max(1, w // 6), max(1, h // 6)))
        small = pygame.transform.smoothscale(small, (max(1, w // 14), max(1, h // 14)))
        small.fill((strength, strength, strength), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_vignette(self, strength: float = 0.55) -> None:
        if self._vignette is None:
            w, h = self.size
            y, x = np.mgrid[0:h // 4, 0:w // 4]
            d = np.hypot((x / (w / 4) - 0.5) * 1.6, (y / (h / 4) - 0.5) * 1.2)
            v = (1 - strength * smoothstep(0.35, 1.0, d)) * 255
            small = pygame.surfarray.make_surface(np.repeat(v.T[..., None], 3, 2).astype(np.uint8))
            self._vignette = pygame.transform.smoothscale(small, self.size)
        self.canvas.blit(self._vignette, (0, 0), special_flags=pygame.BLEND_RGB_MULT)


def to_surface(rgb: np.ndarray, size: tuple[int, int] | None = None) -> pygame.Surface:
    """(h, w, 3) float 0..255 image -> Surface, optionally smooth-scaled to size."""
    surf = pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
    return pygame.transform.smoothscale(surf, size) if size and size != surf.get_size() else surf


# ======================================================================
# the scene
# ======================================================================
import math

import numpy as np
import pygame


SEED = 1
ARMS = 2
PITCH = math.radians(21)        # how tightly the arms wind
BULGE_STARS, DISK_STARS, ARM_STARS = 24_000, 46_000, 28_000
CLOUDS = 700                    # clumpy star clouds along the arms
NURSERIES, NURSERY_STARS = 170, 12  # pink H-II knots along the arms
DUST = 44_000                   # invisible particles that only absorb light
ROTATION = 0.014                # flat rotation curve: angular speed = ROTATION / (r + 0.08)
MYR_PER_SECOND = 9              # galactic years shown in the HUD
CAMERA_DISTANCE = 6.0
DUST_OPACITY = 1.1
SHARP_EXPOSURE, SOFT_EXPOSURE = 0.55, 0.2
GLOW_SCALE = 4                  # the soft glow buffer is 4x smaller than the canvas

BULGE = (1.00, 0.76, 0.50)      # old, warm stars
DISK = (1.00, 0.90, 0.78)
YOUNG = (0.60, 0.76, 1.00)      # hot blue stars in the arms
NURSERY = (1.00, 0.36, 0.62)    # hydrogen-alpha pink
REDDENING = np.array([0.75, 1.0, 1.35])   # dust swallows blue light first
SPACE_TOP, SPACE_BOTTOM = (3, 4, 10), (6, 5, 12)


def blur(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Box blur over the first two axes (repeated, it approaches a Gaussian)."""
    span = 2 * radius + 1
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0)] * img.ndim
            pad[axis] = (radius + 1, radius)
            total = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis, dtype=np.float32)
            ahead = total[span:] if axis == 0 else total[:, span:]
            behind = total[:-span] if axis == 0 else total[:, :-span]
            img = (ahead - behind) / span
    return img


def arm_angle(r, arm):
    """Trailing logarithmic spiral: angle falls as the radius grows."""
    return arm * TAU / ARMS - np.log(np.maximum(r, 0.02) / 0.12) / math.tan(PITCH)


class Galaxy(Scene):
    TITLE, DAY = "one galaxy · 100,000 suns", 1
    LINES = ("this light left before we were born",
             "inner stars hurry, outer ones wait",
             "dust is stars that have not begun",
             "the dark between is only distance")
    BACKGROUND = SPACE_TOP

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        span = min(width, height * 0.8) * 0.36      # screen radius of the disk edge
        self.camera = Camera((width / 2, height * 0.475), span * CAMERA_DISTANCE, CAMERA_DISTANCE)
        # even sizes: the halo below halves this buffer, so any window size works
        self.small = (2 * max(1, width // (2 * GLOW_SCALE)), 2 * max(1, height // (2 * GLOW_SCALE)))

        # --- star populations: radius, angle, height above the disk, colour, brightness, speed
        parts = [self._bulge(rng), self._disk(rng), self._arms(rng), self._nurseries(rng)]
        r, theta, y, color, lum, pattern = (np.concatenate(v) for v in zip(*parts))
        self.stars = self._orbits(rng, r, theta, y, pattern)
        self.color = color * lum[:, None]
        self.count = len(r)

        # --- dust: hugging the inner edge of each arm plus a thin patchy disk
        r = 0.10 + rng.gamma(2.4, 0.16, DUST)
        lane = rng.random(DUST) < 0.7
        theta = np.where(lane, arm_angle(r, rng.integers(ARMS, size=DUST)) + 0.24 + rng.normal(0, 0.15, DUST),
                         rng.uniform(0, TAU, DUST))
        y = rng.normal(0, 0.008 + 0.006 * r, DUST)
        self.dust = self._orbits(rng, r, theta, y, np.full(DUST, 0.6))
        self.dust_weight = np.where(lane, 1.0, 0.5) * smoothstep(1.25, 0.55, r)

        self.background = self._background(rng)
        self.spike = [self._spike_sprite(round(70 * self.k), level / 6) for level in range(1, 7)]
        self.fore = self._foreground(rng)
        self.flare = self._flare_sprite()
        self.layer = pygame.Surface(self.size, 0, 24)
        self.pixels = np.zeros((width, height, 3), np.uint8)     # backing store of the sharp layer
        self.touched = np.zeros(0, np.int64)

    # ------------------------------------------------------------ populations
    def _bulge(self, rng):
        n = BULGE_STARS
        r = 0.22 * rng.gamma(1.4, 0.55, n) ** 1.4               # very concentrated, de Vaucouleurs-like
        lift = rng.uniform(-1, 1, n)                              # point on a sphere, then flattened
        y = r * lift * 0.62
        r = r * np.sqrt(1 - lift ** 2)
        tint = mix(BULGE, (1.0, 0.86, 0.66), rng.random(n))
        return r, rng.uniform(0, TAU, n), y, tint, 0.35 + rng.pareto(2.6, n), np.zeros(n)

    def _disk(self, rng):
        n = DISK_STARS
        r = rng.gamma(1.6, 0.22, n)
        r = r[np.argsort(rng.random(n))]
        arm = rng.integers(ARMS, size=n)
        on_arm = rng.random(n) < 0.35                             # density wave: older stars bunch up too
        theta = np.where(on_arm, arm_angle(r, arm) + rng.normal(0, 0.35, n), rng.uniform(0, TAU, n))
        y = rng.normal(0, 0.018 + 0.02 * np.exp(-r / 0.2), n)
        tint = mix(DISK, BULGE, smoothstep(0.5, 0.05, r) * rng.random(n))
        return r, theta, y, tint, 0.35 + rng.pareto(2.4, n) * 0.9, np.where(on_arm, 0.5, 0.0)

    def _arms(self, rng):
        n = ARM_STARS
        # half the young stars live in clumpy star clouds strung along the arms, half are spread out
        clouds = 0.16 + rng.gamma(2.0, 0.2, CLOUDS)
        cloud_angle = arm_angle(clouds, rng.integers(ARMS, size=CLOUDS)) + rng.normal(0, 0.12, CLOUDS)
        pick = rng.integers(CLOUDS, size=n)
        size = rng.uniform(0.012, 0.035, CLOUDS)[pick]
        clumped = rng.random(n) < 0.5
        r_free = 0.14 + rng.gamma(2.0, 0.2, n)
        r = np.where(clumped, clouds[pick] + rng.normal(0, 1, n) * size, r_free)
        theta = np.where(clumped, cloud_angle[pick] + rng.normal(0, 1, n) * size / np.maximum(r, 0.05),
                         arm_angle(r_free, rng.integers(ARMS, size=n)) + rng.normal(0, 0.16, n))
        spur = ~clumped & (rng.random(n) < 0.25)                   # feathery spurs between the arms
        theta = theta + spur * rng.uniform(0.25, 0.9, n)
        y = rng.normal(0, 0.010, n)
        tint = mix(YOUNG, (0.92, 0.95, 1.0), rng.random(n) ** 2)
        lum = (0.3 + rng.pareto(1.7, n)) * smoothstep(1.35, 0.7, r)
        return r, theta, y, tint, np.minimum(lum, 14), np.ones(n)

    def _nurseries(self, rng):
        knots = 0.22 + rng.gamma(2.2, 0.17, NURSERIES)
        angles = arm_angle(knots, rng.integers(ARMS, size=NURSERIES)) + rng.normal(0, 0.05, NURSERIES)
        r = np.repeat(knots, NURSERY_STARS) + rng.normal(0, 0.008, NURSERIES * NURSERY_STARS)
        theta = np.repeat(angles, NURSERY_STARS) + rng.normal(0, 0.012, NURSERIES * NURSERY_STARS)
        n = len(r)
        tint = mix(NURSERY, (1.0, 0.62, 0.78), rng.random(n) * 0.5)
        return r, theta, rng.normal(0, 0.006, n), tint, 0.6 + rng.pareto(2.0, n), np.ones(n)

    def _orbits(self, rng, r, theta, y, pattern):
        """Orbit data plus a scattered starting point for the opening condensation."""
        own = ROTATION / (r + 0.08)                               # differential rotation
        wave = ROTATION / (0.6 + 0.08)                            # arm pattern speed
        rate = own + (wave - own) * pattern * 0.6                 # arm stars partly follow the wave
        n = len(r)
        cloud = rng.normal(0, 1, (n, 3)) * np.array([1.6, 0.9, 1.6]) + rng.normal(0, 0.15, (n, 3))
        delay = 0.15 + 1.6 * rng.random(n) + 0.6 * np.minimum(r, 1.2)
        return dict(r=r, theta=theta, y=y, rate=rate, cloud=cloud, delay=delay)

    def positions(self, o, seconds):
        """World positions at a time: disk in the x-z plane, y up."""
        form = smoothstep(o["delay"], o["delay"] + 2.2, seconds)   # 0 = scattered dust, 1 = in orbit
        angle = o["theta"] + o["rate"] * seconds + (1 - form) * 2.4   # swirl inwards while forming
        disk = np.stack([o["r"] * np.cos(angle), o["y"], o["r"] * np.sin(angle)], axis=1)
        return disk + (o["cloud"] - disk) * (1 - form)[:, None] ** 2, form

    # ------------------------------------------------------------ static layers
    def _background(self, rng):
        w, h = self.size
        g = np.linspace(0, 1, h)[:, None, None]
        img = np.broadcast_to(mix(SPACE_TOP, SPACE_BOTTOM, g[..., 0]), (h, w, 3)).copy()
        n = 3500                                                  # far, faint stars
        xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
        img[ys, xs] += (rng.pareto(3.0, n)[:, None] * 34 + 6) * mix((0.8, 0.85, 1.0), (1.0, 0.9, 0.8), rng.random(n))
        surf = to_surface(img)
        for _ in range(14):                                       # tiny distant galaxies
            size = rng.uniform(5, 16) * self.k
            blob = pygame.Surface((round(size * 4), round(size * 4)))
            c = [int(v) for v in np.array((40, 34, 30)) * rng.uniform(0.5, 1.2)]
            pygame.draw.ellipse(blob, c, blob.get_rect().inflate(-size * 2, -size * rng.uniform(2.6, 3.6)))
            blob = pygame.transform.rotate(pygame.transform.smoothscale(
                pygame.transform.smoothscale(blob, (6, 6)), blob.get_size()), rng.uniform(0, 360))
            surf.blit(blob, (rng.uniform(0, w), rng.uniform(0, h)), special_flags=pygame.BLEND_RGB_ADD)
        return surf

    def _spike_sprite(self, radius, level):
        """JWST-style six-point diffraction spikes around a bright foreground star."""
        r = radius
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
        d = np.hypot(x, y) + 1e-6
        light = np.exp(-d / (0.06 * r)) * 1.4
        for a in (0, 60, 120, 90):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            along, across = np.abs(x * c + y * s), np.abs(-x * s + y * c)
            weight = 0.35 if a == 90 else 1.0
            light += weight * np.exp(-across / 0.9) * np.clip(1 - along / r, 0, 1) ** 2.2
        return to_surface(np.minimum(light, 1)[..., None] * np.array([235, 240, 255]) * level)

    def _foreground(self, rng):
        w, h = self.size
        n = 90
        return dict(x=rng.uniform(0, w, n), y=rng.uniform(0, h, n), depth=rng.uniform(0.3, 1.0, n),
                    lum=0.4 + rng.pareto(1.6, n), speed=rng.uniform(1.5, 4.0, n), phase=rng.uniform(0, TAU, n),
                    color=mix((0.75, 0.85, 1.0), (1.0, 0.85, 0.7), rng.random(n)), spiky=np.arange(n) < 5)

    def _flare_sprite(self):
        """Soft halo plus a faint horizontal anamorphic streak for the galactic core."""
        w, h = round(900 * self.k), round(140 * self.k)
        y, x = np.mgrid[-h // 2:h // 2, -w // 2:w // 2].astype(float)
        streak = np.exp(-np.abs(y) / (2.2 * self.k)) * np.exp(-np.abs(x) / (110 * self.k))
        halo = np.exp(-np.hypot(x, y) / (40 * self.k))
        return to_surface(streak[..., None] * np.array([120, 150, 255]) + halo[..., None] * np.array([255, 220, 170]) * 0.7)

    # ------------------------------------------------------------ rendering
    def project(self, pos, roll):
        sx, sy, depth = self.camera.project(pos)
        cx, cy = self.camera.center
        c, s = math.cos(roll), math.sin(roll)
        dx, dy = sx - cx, sy - cy
        return cx + dx * c - dy * s, cy + dx * s + dy * c, depth

    @staticmethod
    def corners(sx, sy, w, h):
        """Bilinear footprint of each point: four pixel indices (x-major, as pygame stores them)
        and their weights, so a star sliding between pixels never flickers."""
        x0, y0 = np.floor(sx), np.floor(sy)
        inside = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
        fx, fy = (sx - x0)[inside].astype(np.float32), (sy - y0)[inside].astype(np.float32)
        idx = (x0[inside] * h + y0[inside]).astype(np.int64)
        idx = np.concatenate([idx, idx + h, idx + 1, idx + h + 1])
        wts = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        return idx, wts, inside

    def splat(self, sx, sy, rgb, shape):
        """Dense (w, h, 3) light buffer - used for the small glow layer."""
        w, h = shape
        idx, wts, inside = self.corners(sx, sy, w, h)
        rgb = np.tile(rgb[inside].astype(np.float32), (4, 1)) * wts[:, None]
        out = np.empty((w * h, 3), np.float32)
        for c in range(3):
            out[:, c] = np.bincount(idx, rgb[:, c], minlength=w * h)
        return out.reshape(w, h, 3)

    def sharp_layer(self, sx, sy, rgb):
        """Full-resolution pin-point stars. Only the touched pixels are summed and written, which
        is far cheaper than developing a whole 2.6 megapixel float image every frame."""
        w, h = self.size
        idx, wts, inside = self.corners(sx, sy, w, h)
        light = rgb[inside] * SHARP_EXPOSURE
        light = np.minimum(light / (1 + light) * 300, 255).astype(np.float32)   # per-star tone curve
        pixels, slot = np.unique(idx, return_inverse=True)
        value = np.empty((len(pixels), 3), np.float32)
        for c in range(3):
            value[:, c] = np.bincount(slot, wts * np.tile(light[:, c], 4), minlength=len(pixels))
        flat = self.pixels.reshape(-1, 3)
        flat[self.touched] = 0                                     # clear last frame's stars
        flat[pixels] = np.minimum(value, 255)
        self.touched = pixels
        pygame.surfarray.blit_array(self.layer, self.pixels)
        return self.layer

    @staticmethod
    def develop(light, exposure):
        """Film-like tone curve: bright cores roll off smoothly instead of clipping."""
        light = light * exposure
        return np.minimum(light / (1 + light) * 290, 255).astype(np.uint8)

    def extinction(self, seconds, roll, star_x, star_y, star_depth):
        """How much light each star keeps after passing through the dust in front of it."""
        pos, form = self.positions(self.dust, seconds)
        sx, sy, depth = self.project(pos, roll)
        w, h = self.small
        ix, iy = (sx / GLOW_SCALE).astype(int), (sy / GLOW_SCALE).astype(int)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        cell = iy[ok] * w + ix[ok]
        weight = (self.dust_weight * form ** 3)[ok]
        amount = np.bincount(cell, weight, minlength=w * h)
        mean_depth = np.bincount(cell, weight * depth[ok], minlength=w * h) / np.maximum(amount, 1e-6)
        amount = blur(amount.reshape(h, w), 2).ravel()
        sx_i = np.clip((star_x / GLOW_SCALE).astype(int), 0, w - 1)
        sy_i = np.clip((star_y / GLOW_SCALE).astype(int), 0, h - 1)
        cell = sy_i * w + sx_i
        behind = np.clip(0.5 + (star_depth - mean_depth[cell]) * 4.0, 0.08, 1.0)   # light from behind the lane
        tau = amount[cell] * behind * DUST_OPACITY
        return np.exp(-tau[:, None] * REDDENING)

    def draw(self, seconds):
        w, h = self.size
        swing = float(smoothstep(2.5, 24.5, seconds))
        tilt = mix(0.06, 1.18, swing).item()                   # edge-on -> nearly face-on
        roll = mix(-0.42, -0.14, swing).item()
        self.camera.set(0.35 + 0.012 * seconds, tilt)

        pos, form = self.positions(self.stars, seconds)
        sx, sy, depth = self.project(pos, roll)
        light = self.color * (0.25 + 0.75 * form)[:, None] * self.extinction(seconds, roll, sx, sy, depth)

        # foreground stars: fixed in space, a little parallax as the camera swings, twinkling
        f = self.fore
        twinkle = f["lum"] * (0.75 + 0.25 * np.sin(seconds * f["speed"] + f["phase"])) * smoothstep(0.0, 2.0, seconds)
        fx, fy = f["x"] + tilt * 30 * self.k * f["depth"], (f["y"] - tilt * 90 * self.k * f["depth"]) % h
        fore_rgb = f["color"] * twinkle[:, None] * 2.5

        # sharp layer: pin-point stars at full resolution
        layer = self.sharp_layer(np.concatenate([sx, fx]), np.concatenate([sy, fy]),
                                 np.concatenate([light, fore_rgb]))
        canvas = self.canvas
        canvas.blit(self.background, (0, 0))
        canvas.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        # soft layer: unresolved starlight, nebular glow and bloom, from a 4x smaller buffer
        gw, gh = self.small
        soft = self.splat(sx / GLOW_SCALE, sy / GLOW_SCALE, light, (gw, gh))
        half = soft.reshape(gw // 2, 2, gh // 2, 2, 3).mean(axis=(1, 3))     # wide halo at half size
        wide = blur(half, 7).repeat(2, axis=0).repeat(2, axis=1)
        soft = blur(soft, 1) * 0.5 + blur(soft, 4) * 0.33 + wide * 0.17
        glow = pygame.surfarray.make_surface(self.develop(soft, SOFT_EXPOSURE))
        canvas.blit(pygame.transform.smoothscale(glow, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        # core flare, breathing slowly and growing as the bright bulge turns towards us
        core = self.project(np.zeros((1, 3)), roll)
        strength = float(smoothstep(1.5, 5.0, seconds)) * (0.40 + 0.18 * swing + 0.05 * math.sin(seconds * 1.3))
        flare = self.flare.copy()
        flare.fill([round(255 * strength)] * 3, special_flags=pygame.BLEND_RGB_MULT)
        canvas.blit(flare, flare.get_rect(center=(core[0][0], core[1][0])), special_flags=pygame.BLEND_RGB_ADD)

        # a handful of bright foreground stars with diffraction spikes
        for i in np.flatnonzero(f["spiky"]):
            level = min(5, int(twinkle[i] * 1.6))
            sprite = self.spike[level]
            canvas.blit(sprite, sprite.get_rect(center=(fx[i], fy[i])), special_flags=pygame.BLEND_RGB_ADD)

        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"stars {self.count:,}", f"tilt {math.degrees(tilt):4.1f}°",
                                     f"+{seconds * MYR_PER_SECOND:5.1f} Myr"])
        return canvas


if __name__ == "__main__":
    run(Galaxy, "day01_galaxy", "A spiral galaxy of 100,000 stars forms from dust and turns towards us.")
