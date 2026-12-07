# -*- coding: utf-8 -*-
"""修订版论文 docx 生成器（框架与排版辅助）。

用法：python paper_build.py
输入：paper_refs.py（参考文献表）、paper_content.py（正文块列表）、
      sfc_experiment/figs/*.png（图）、sfc_experiment/data/*.csv（表格数据）
输出：论文_修订.docx
"""
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt

import paper_content
import paper_refs

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, '论文.docx')
OUT = os.path.join(HERE, '论文_修订.docx')
FIGS = os.path.join(HERE, 'sfc_experiment', 'figs')

SONG, HEI, KAI, TNR, CONS, XINSONG = '宋体', '黑体', '楷体', 'Times New Roman', 'Consolas', '新宋体'
LINE = 15.6          # 正文行距（固定值，与原文一致）

CITE = re.compile(r'\[\[([^\]]+)\]\]')
RICH = re.compile(r'(\$[^$]*\$|_\{[^}]*\}|\^\{[^}]*\})')


# --------------------------------------------------------------------------
# 基础排版
# --------------------------------------------------------------------------
def _set_run(run, ascii_font=TNR, ea=SONG, size=9.0, bold=False, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = ascii_font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:ascii'), ascii_font)
    rFonts.set(qn('w:hAnsi'), ascii_font)
    rFonts.set(qn('w:eastAsia'), ea)
    rFonts.set(qn('w:cs'), ascii_font)


def _fmt_par(p, align=None, first_line=None, line=LINE, before=0, after=0):
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    pf.first_line_indent = first_line
    if line is not None:
        pf.line_spacing = Pt(line)
    if before is not None:
        pf.space_before = Pt(before)
    if after is not None:
        pf.space_after = Pt(after)


LETTERS = re.compile(r'([A-Za-z\u0370-\u03ff]+)')
NUMBERING = {}          # 引用键 -> 编号（按正文首次出现顺序）

# 中文与西文缩写之间的空格：按作者要求统一去除（数字与单位之间的空格保留）
_CJK = '\u4e00-\u9fff'
_CJK_P = '，。；：、（）《》“”‘’！？'
_LAT = 'A-Za-z\u0370-\u03ff'
_TIGHT = [
    re.compile(r'(?<=[%s%s])\s+(?=[%s])' % (_CJK, _CJK_P, _LAT)),
    re.compile(r'(?<=[%s%%）)}\$])\s+(?=[%s%s])' % (_LAT, _CJK, _CJK_P)),
    re.compile(r'(?<=[%s%s])\s+(?=\$)' % (_CJK, _CJK_P)),
]


def _tighten(text):
    """去掉中文与西文缩写（含希腊字母变量）之间的空格，其余空格保留。

    数学式 $...$ 内部的空格（如 "=" 两侧）不受影响；数字与单位之间的空格
    （如 "112.1 W"、"10 s"）以及章节编号后的空格（如 "3.1 网络"）保留。
    """
    s = text
    for pat in _TIGHT:
        s = pat.sub('', s)
    return s


def _emit_plain(p, text, size, ea, ascii_font, bold, math, sub, sup):
    tokens = LETTERS.split(text) if math else [text]
    for tok in tokens:
        if not tok:
            continue
        r = p.add_run(tok)
        is_letter = math and bool(LETTERS.fullmatch(tok))
        _set_run(r, TNR if math else ascii_font, ea, size, bold, italic=is_letter)
        if sub:
            r.font.subscript = True
        if sup:
            r.font.superscript = True


def _emit(p, text, size, ea, ascii_font, bold, math=False, sub=False,
          sup=False):
    """逐字符扫描：$..$ 为数学式（字母斜体），_{} / ^{} 为上下标。"""
    i, n = 0, len(text)
    while i < n:
        if text[i] == '$':
            j = text.find('$', i + 1)
            if j > i:
                _emit(p, text[i + 1:j], size, ea, ascii_font, bold, True, sub, sup)
                i = j + 1
                continue
            _emit_plain(p, '$', size, ea, ascii_font, bold, False, sub, sup)
            i += 1
            continue
        if text.startswith('_{', i) or text.startswith('^{', i):
            j = text.find('}', i + 2)
            if j > i:
                inner = text[i + 2:j]
                m = math or ('$' in inner)
                inner = inner.replace('$', '')
                if text[i] == '_':
                    _emit(p, inner, size, ea, ascii_font, bold, m, True, sup)
                else:
                    _emit(p, inner, size, ea, ascii_font, bold, m, sub, True)
                i = j + 1
                continue
            _emit_plain(p, text[i], size, ea, ascii_font, bold, False, sub, sup)
            i += 1
            continue
        k = i
        while k < n and text[k] != '$' and not text.startswith('_{', k) \
                and not text.startswith('^{', k):
            k += 1
        _emit_plain(p, text[i:k], size, ea, ascii_font, bold, math, sub, sup)
        i = k


def _cite_label(keys):
    nums = []
    for k in keys.split(','):
        k = k.strip()
        if k:
            nums.append(NUMBERING[k])
    return '[%s]' % compact(nums)


def add_rich(p, text, size=9.0, ea=SONG, ascii_font=TNR, bold=False):
    """支持 $数学式$、_{下标}、^{上标} 与 [[引用键]]。"""
    text = _tighten(text)
    for part in re.split(r'(\[\[[^\]]*\]\])', text):
        if not part:
            continue
        if part.startswith('[[') and part.endswith(']]'):
            r = p.add_run(_cite_label(part[2:-2]))
            _set_run(r, TNR, SONG, size)
            r.font.superscript = True
        else:
            _emit(p, part, size, ea, ascii_font, bold)


# --------------------------------------------------------------------------
# 块渲染
# --------------------------------------------------------------------------
def render_title(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=12, after=12)
    r = p.add_run(_tighten(text))
    _set_run(r, HEI, HEI, 18, bold=True)


def render_author(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2)
    r = p.add_run(text)
    _set_run(r, KAI, KAI, 12)


def render_affil(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
    r = p.add_run(text)
    _set_run(r, SONG, SONG, 7.5)


def render_abstract(doc, text, size=9.0):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=4, after=None, line=15.6)
    add_rich(p, text, size=size, ea=KAI, ascii_font=KAI)
    return p


def render_h1(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4)
    r = p.add_run(_tighten(text))
    _set_run(r, SONG, SONG, 12)


def render_h2(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3)
    r = p.add_run(_tighten(text))
    _set_run(r, HEI, HEI, 9)


def render_h3(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2)
    r = p.add_run(_tighten(text))
    _set_run(r, SONG, SONG, 9, bold=True)


def render_body(doc, text, indent=True):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, first_line=Pt(18) if indent else None)
    add_rich(p, text, size=9.0)
    return p


def render_eq(doc, text, num):
    """公式：居中，编号右对齐（利用制表位）。"""
    p = doc.add_paragraph()
    _fmt_par(p, None, before=6, after=6)
    pf = p.paragraph_format
    width = doc.sections[0].page_width - doc.sections[0].left_margin - \
        doc.sections[0].right_margin
    pf.tab_stops.add_tab_stop(Emu(int(width / 2)), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Emu(int(width)), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run('\t')
    add_rich(p, text, size=9.0)
    r = p.add_run('\t(%s)' % num)
    _set_run(r, TNR, SONG, 9.0)


def render_en_title(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=10, after=3)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 12, bold=True)


def render_en_author(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 10.5)


def render_en_affil(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 7.5)


def render_en_abstract(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=4, after=2)
    add_rich(p, text, size=9.0, ea=TNR, ascii_font=TNR)
    return p


def render_en_title(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=10, after=3)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 12, bold=True)


def render_en_author(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 10.5)


def render_en_affil(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, after=2)
    r = p.add_run(text)
    _set_run(r, TNR, TNR, 7.5)


def render_en_abstract(doc, text):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=4, after=2)
    add_rich(p, text, size=9.0, ea=TNR, ascii_font=TNR)
    return p


def render_caption(doc, text, kind='table'):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3)
    if kind == 'table':
        add_rich(p, text, size=9.0, ea=HEI, ascii_font=HEI, bold=True)
    else:
        add_rich(p, text, size=9.0)


def _set_tbl_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge, sz in (('top', 12), ('bottom', 12)):
        el = OxmlElement('w:' + edge)
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), '000000')
        borders.append(el)
    for edge in ('left', 'right', 'insideH', 'insideV'):
        el = OxmlElement('w:' + edge)
        el.set(qn('w:val'), 'none')
        el.set(qn('w:sz'), '0')
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), 'auto')
        borders.append(el)
    tblPr.insert_element_before(
        borders, 'w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook',
        'w:tblCaption', 'w:tblDescription')


def _cell_bottom_border(cell, sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement('w:tcBorders')
    el = OxmlElement('w:bottom')
    el.set(qn('w:val'), 'single')
    el.set(qn('w:sz'), str(sz))
    el.set(qn('w:space'), '0')
    el.set(qn('w:color'), '000000')
    borders.append(el)
    tcPr.insert_element_before(
        borders, 'w:shd', 'w:noWrap', 'w:tcMar', 'w:textDirection',
        'w:tcFitText', 'w:vAlign', 'w:hideMark')


def render_table(doc, spec):
    header, rows = spec['header'], spec['rows']
    caption = spec['caption']
    size = spec.get('size', 8.0)
    first_left = spec.get('first_left', True)
    render_caption(doc, caption, 'table')
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(header))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    _set_tbl_borders(tbl)
    widths = spec.get('widths')
    for j, txt in enumerate(header):
        cell = tbl.cell(0, j)
        p = cell.paragraphs[0]
        _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, line=None, before=1.5, after=1.5)
        add_rich(p, txt, size=size, ea=SONG)
        _cell_bottom_border(cell)
    for i, row in enumerate(rows, start=1):
        for j, txt in enumerate(row):
            p = tbl.cell(i, j).paragraphs[0]
            align = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_left) \
                else WD_ALIGN_PARAGRAPH.CENTER
            _fmt_par(p, align, line=None, before=1.5, after=1.5)
            add_rich(p, str(txt), size=size, ea=SONG)
    if widths:
        for j, w in enumerate(widths):
            for row in tbl.rows:
                row.cells[j].width = Inches(w)
    if spec.get('note'):
        p = doc.add_paragraph()
        _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=6)
        add_rich(p, spec['note'], size=7.5)
    else:
        p = doc.add_paragraph()
        _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, before=0, after=4, line=6)
    return tbl


def render_figure(doc, spec):
    path = os.path.join(FIGS, spec['file'])
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2)
    p.add_run().add_picture(path, width=Inches(spec.get('width', 5.4)))
    render_caption(doc, spec['caption'], 'figure')


def render_algorithm(doc, spec):
    for i, line in enumerate(spec['lines']):
        p = doc.add_paragraph()
        _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, line=13, before=2 if i == 0 else 0,
                 after=2)
        add_rich(p, line, size=9.0, ea=XINSONG, ascii_font=CONS)
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.LEFT, line=6, after=6)


def render_bullet(doc, text, level=0):
    p = doc.add_paragraph()
    _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY,
             first_line=Pt(18) if level == 0 else Pt(18),
             before=0, after=0)
    add_rich(p, text, size=9.0)
    return p


def render_refs(doc, entries):
    render_h1(doc, '参考文献')
    for i, entry in enumerate(entries, start=1):
        p = doc.add_paragraph()
        _fmt_par(p, WD_ALIGN_PARAGRAPH.JUSTIFY, line=14, before=0, after=2)
        p.paragraph_format.left_indent = Pt(20)
        p.paragraph_format.first_line_indent = Pt(-20)
        add_rich(p, '[%d] %s' % (i, entry), size=8)


# --------------------------------------------------------------------------
# 引用编号：按正文首次出现顺序
# --------------------------------------------------------------------------
def compact(nums):
    nums = sorted(nums)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append('%d-%d' % (nums[i], nums[j]))
        else:
            out.extend(str(n) for n in nums[i:j + 1])
        i = j + 1
    return ','.join(out)


def _iter_texts(blocks):
    for kind, payload in blocks:
        if kind in ('p', 'bullet', 'abstract', 'h1', 'h2', 'h3', 'title',
                    'author', 'affil', 'entitle', 'enauthor', 'enaffil',
                    'enabstract'):
            yield payload
        elif kind == 'eq':
            yield payload[0]
        elif kind in ('table', 'figure'):
            yield payload['caption']
            if kind == 'table':
                yield payload['header'][0]
                for row in payload['rows']:
                    for c in row:
                        yield str(c)
                if payload.get('note'):
                    yield payload['note']
        elif kind == 'alg':
            for line in payload['lines']:
                yield line


def build_numbering(blocks):
    order = {}
    for text in _iter_texts(blocks):
        for m in CITE.finditer(text):
            for key in m.group(1).split(','):
                key = key.strip()
                if key and key not in order:
                    order[key] = len(order) + 1
    return order


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    blocks = paper_content.blocks()
    numbering = build_numbering(blocks)
    NUMBERING.update(numbering)
    missing = [k for k in numbering if k not in paper_refs.REFS]
    if missing:
        raise KeyError('缺少参考文献：%s' % missing)
    unused = [k for k in paper_refs.REFS if k not in numbering]
    if unused:
        print('提示：未被引用的文献（不会输出）：%s' % unused)

    doc = Document(BASE)
    body = doc.element.body
    for child in list(body.iterchildren()):
        if child.tag == qn('w:sectPr'):
            continue
        body.remove(child)

    for kind, payload in blocks:
        if kind == 'title':
            render_title(doc, payload)
        elif kind == 'author':
            render_author(doc, payload)
        elif kind == 'affil':
            render_affil(doc, payload)
        elif kind == 'abstract':
            render_abstract(doc, payload)
        elif kind == 'entitle':
            render_en_title(doc, payload)
        elif kind == 'enauthor':
            render_en_author(doc, payload)
        elif kind == 'enaffil':
            render_en_affil(doc, payload)
        elif kind == 'enabstract':
            render_en_abstract(doc, payload)
        elif kind == 'h1':
            render_h1(doc, payload)
        elif kind == 'h2':
            render_h2(doc, payload)
        elif kind == 'h3':
            render_h3(doc, payload)
        elif kind == 'p':
            render_body(doc, payload)
        elif kind == 'bullet':
            render_bullet(doc, payload)
        elif kind == 'eq':
            render_eq(doc, payload[0], payload[1])
        elif kind == 'table':
            render_table(doc, payload)
        elif kind == 'figure':
            render_figure(doc, payload)
        elif kind == 'alg':
            render_algorithm(doc, payload)
        elif kind == 'refs':
            ordered = sorted(numbering.items(), key=lambda kv: kv[1])
            render_refs(doc, [paper_refs.REFS[k] for k, _ in ordered])
        else:
            raise ValueError(kind)

    doc.save(OUT)
    print('已生成：%s' % OUT)
    print('参考文献条数：%d' % len(numbering))


if __name__ == '__main__':
    main()
