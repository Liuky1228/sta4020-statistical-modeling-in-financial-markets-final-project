"""Build the STA4020 report from frozen project artifacts. No model execution."""
import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE.parent
from PIL import Image as PILImage
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Flowable, KeepTogether, Paragraph, Spacer, Table, TableStyle

FONT=Path('C:/Windows/Fonts')
for tag,file in [('TNR','times.ttf'),('TNR-B','timesbd.ttf'),('TNR-I','timesi.ttf'),('TNR-BI','timesbi.ttf')]:
    pdfmetrics.registerFont(TTFont(tag,str(FONT/file)))
pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNR-B',italic='TNR-I',boldItalic='TNR-BI')
W,H=A4; M=49; BODY=W-2*M; TOP=H-47; BOTTOM=49
INK=colors.HexColor('#171717'); MUTED=colors.HexColor('#3F3F3F')
def style(name,size,leading,**kw):return ParagraphStyle(name,fontName='TNR',fontSize=size,leading=leading,textColor=INK,**kw)
ST={
    'body':style('body',11.1,14.0,spaceAfter=5.8,allowWidows=0,allowOrphans=0),
    'small':style('small',9.55,12.0,spaceAfter=6,allowWidows=0,allowOrphans=0),
    'section':style('section',13.2,16.2,spaceBefore=15,spaceAfter=6,keepWithNext=True),
    'sub':style('sub',10.9,13.6,spaceBefore=9,spaceAfter=4,keepWithNext=True),
    'hero':style('hero',22,25,spaceAfter=7,keepWithNext=True),
    'caption':style('caption',9.25,11.8,spaceBefore=5,spaceAfter=8),
    'cell':style('cell',9.8,12.0), 'headcell':style('headcell',9.7,11.7),
    'ref':style('ref',10.4,12.7,spaceAfter=4.5,leftIndent=19,firstLineIndent=-19,allowWidows=0,allowOrphans=0),
}
ST['numcell']=style('numcell',9.8,12.0,alignment=TA_RIGHT)
ST['numhead']=style('numhead',9.7,11.7,alignment=TA_RIGHT)
def plain_dashes(s):return str(s).translate({x:45 for x in range(0x2010,0x2016)})

TEX_PREAMBLE = r'''\documentclass[11pt]{article}
\usepackage{amsmath,amssymb}
\DeclareMathSizes{12}{12}{8}{6}
\DeclareMathOperator*{\argmin}{arg\,min}
\pagestyle{empty}
\hoffset=-1in
\voffset=-1in
\newbox\equationbox
\newdimen\equationwidth
\newdimen\equationheight
\newcommand{\eqpage}[1]{%
  \setbox\equationbox=\hbox{\fontsize{12}{15}\selectfont$\displaystyle #1$}%
  \equationwidth=\dimexpr\wd\equationbox+6bp\relax
  \equationheight=\dimexpr\ht\equationbox+\dp\equationbox+6bp\relax
  \shipout\vbox{\special{papersize=\the\equationwidth,\the\equationheight}%
    \kern3bp\hbox{\kern3bp\box\equationbox}}%
}
\begin{document}
'''


def equation_source(equations):
    blocks = []
    for equation in equations:
        lines = equation.expressions
        if len(lines) > 1:
            environment = 'aligned' if all('&' in line for line in lines) else 'gathered'
            body = '\\begin{' + environment + '}\n' + (' \\\\'+'\n').join(lines) + '\n\\end{' + environment + '}'
        else:
            body = lines[0]
        blocks.append(f'% Equation {equation.number}\n\\eqpage{{{body}}}\n')
    return TEX_PREAMBLE + ''.join(blocks) + '\\end{document}\n'

class Equation(Flowable):
    def __init__(self, expressions, number):
        super().__init__()
        self.expressions = expressions
        self.number = number
        self.spaceAfter = 4

    def wrap(self,w,h):
        self.width = w
        self.math_width = float(self.math_page.mediabox.width)
        self.math_height = float(self.math_page.mediabox.height)
        if self.math_width > w-48:
            raise ValueError(f'Break equation {self.number} across lines')
        self.height = self.math_height + 4
        return w, self.height

    def draw(self):
        c = self.canv
        x, y = c.absolutePosition((self.width-self.math_width)/2,2)
        self.placement = (c.getPageNumber()-1,x,y)
        c.setFont('TNR',9.5)
        c.setFillColor(INK)
        c.drawRightString(self.width,self.height/2-3,f'({self.number})')

class Heading(Paragraph):
    def __init__(self,title,level):
        super().__init__('<b>'+escape(title)+'</b>',ST['section' if level==0 else 'sub'])
        self.title=title
        self.level=level

class KeepHeadingWithStart(KeepTogether):
    def split(self, width, height):
        # Keep the heading with the first fragment of splittable content.
        parts = self._content
        following = parts[-1]
        if isinstance(following, (Paragraph, Table)):
            super().wrap(width, height)
            _, full_height = following.wrapOn(self.canv, width, height)
            remaining = height - (self._H - full_height)
            if remaining > 0 and following.splitOn(self.canv, width, remaining):
                return parts
        return super().split(width, height)


class Doc(BaseDocTemplate):
    def afterFlowable(self,f):
        if isinstance(f,Heading):
            self.heading_count = getattr(self,'heading_count',0)+1
            key=f'heading-{self.heading_count}'
            self.canv.bookmarkHorizontalAbsolute(key,self.frame._y+f.height)
            self.canv.addOutlineEntry(f.title,key,f.level,closed=f.level==0)


class CaptionedFigure(Flowable):
    def __init__(self, path, width, height, caption):
        super().__init__()
        self.path = str(path)
        self.image_width = width
        self.image_height = height
        self.caption = caption

    def wrap(self, width, height):
        _, caption_height = self.caption.wrap(width, height)
        available = height - caption_height - 17
        # Give the figure a little flexibility at the foot of a page.
        self.scale = min(1, available / self.image_height) if available >= 0.82 * self.image_height else 1
        self.width = width
        self.height = self.image_height * self.scale + caption_height + 17
        self.caption_height = caption_height
        return width, self.height

    def draw(self):
        width = self.image_width * self.scale
        self.canv.drawImage(self.path, (self.width-width)/2, self.caption_height+13,
                            width=width, height=self.image_height*self.scale, mask='auto')
        self.caption.drawOn(self.canv, 0, 8)

ATLAS='output/figure_atlas_20261110'; LINEAR='output/linear_signal_comparison_20261110'; ECON='output/return_economic_attribution_20261110'; ROLL='output/deep_window_comparison_20261110'
FIGURES='output/pdf/figure_supplement_v3'
USED={}; STORY=[]; HEADINGS=[]; NE=NF=NT=0
SECTIONS={1:'Data, universe and workflow',2:'Return Model',3:'Risk Model',4:'Portfolio Construction',5:'Empirical Results',6:'References'}
def file(p):
    p=str(p);q=ROOT/p;assert q.is_file(),p;USED[p]=q;return q
def js(p):return json.loads(file(p).read_text('utf-8'))
def rows(p):
    with file(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def text(s):STORY.append(Paragraph(plain_dashes(s),ST['body']))
def small(s):STORY.append(Paragraph(plain_dashes(s),ST['small']))
def sub(s):STORY.append(Paragraph('<b>'+plain_dashes(s)+'</b>',ST['sub']))
def eq(*expressions):
    global NE
    NE+=1;STORY.append(Equation(expressions,NE))
def page(sec,topic,title,first=False):
    if first:
        STORY.append(Paragraph('<b>'+escape(title)+'</b>',ST['hero']))
    new_section = not HEADINGS or HEADINGS[-1]['section'] != sec
    if new_section:
        section_title=f'{sec}. {SECTIONS[sec]}'
        STORY.append(Heading(section_title,0))
    if title and not first and sec != 6:
        STORY.append(Heading(title,1))
    HEADINGS.append({'section':sec,'topic':topic,'title':title})
def table(headers,data,widths,note=None,title=None):
    global NT
    NT+=1
    caption=Paragraph(plain_dashes(f'<b>Table {NT}.</b> {title}'),ST['caption']) if title else None
    def numerical(j):return j>0 and all(re.fullmatch(r'[+−-]?[0-9][0-9,.]*(?:%|/[0-9,]+)?',str(row[j])) for row in data)
    num=[numerical(j) for j in range(len(headers))]
    arr=[[Paragraph(f'<b>{plain_dashes(h)}</b>',ST['numhead' if num[j] else 'headcell']) for j,h in enumerate(headers)]]+[[Paragraph(plain_dashes(x),ST['numcell' if num[j] else 'cell']) for j,x in enumerate(row)] for row in data]
    header_row = 0
    if caption:
        arr.insert(0, [caption] + [''] * (len(headers) - 1))
        header_row = 1
    t=Table(arr,colWidths=[BODY*x/sum(widths) for x in widths],hAlign='LEFT',repeatRows=(header_row,))
    rules = [
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('LINEABOVE',(0,header_row),(-1,header_row),.8,INK),
        ('LINEBELOW',(0,header_row),(-1,header_row),.45,INK),
        ('LINEBELOW',(0,-1),(-1,-1),.7,INK),
    ]
    if caption:
        rules.extend([
            ('SPAN',(0,0),(-1,0)),
            ('LEFTPADDING',(0,0),(-1,0),0),('RIGHTPADDING',(0,0),(-1,0),0),
            ('TOPPADDING',(0,0),(-1,0),5),('BOTTOMPADDING',(0,0),(-1,0),8),
        ])
    t.setStyle(TableStyle(rules))
    STORY.append(t)
    if note:STORY.append(Paragraph(plain_dashes(note),ST['small']))
    STORY.append(Spacer(1,4))
def figure(rel,caption,max_h=233):
    global NF
    NF+=1;q=file(rel)
    with PILImage.open(q) as im:w,h=im.size
    scale=min(BODY/w,max_h/h)
    label=Paragraph(plain_dashes(f'<b>Figure {NF}.</b> {caption}'),ST['caption'])
    STORY.append(CaptionedFigure(q,w*scale,h*scale,label))
def ref(n,text,link=None):
    if link:text+=f' <link href="{escape(link)}" color="#171717"><u>Source</u></link>.'
    STORY.append(Paragraph(plain_dashes(f'[{n}] {text}'),ST['ref']))
def number(x,d=3):return f'{float(x):.{d}f}'
def percent(x):return f'{100*float(x):.2f}%'
def ci(x,d=3):return '['+', '.join(number(v,d) for v in x)+']'

def chrome(c,d):
    c.setTitle('Forecasting and Managing Risk in the CSI 800');c.setAuthor('STA4020 Final Project Group');c.setSubject('Frozen data through 6 November 2026')
    c.setFillColor(MUTED)
    c.setFont('TNR',9)
    c.drawCentredString(W/2,28,str(d.page))


def load_equation_pages(equations, tectonic, bundle):
    tex_path = HERE/'equations_cm.tex'
    pdf_path = tex_path.with_suffix('.pdf')
    source = equation_source(equations)
    if tectonic:
        tex_path.write_text(source,encoding='ascii')
        subprocess.run([str(tectonic),'--only-cached','--bundle',str(bundle),'--format','latex.fmt',str(tex_path)],check=True)
    elif not tex_path.is_file() or tex_path.read_text('ascii') != source or not pdf_path.is_file():
        raise ValueError('Compile equations_cm.tex with LaTeX to refresh the equation PDF.')
    reader = PdfReader(pdf_path)
    if len(reader.pages) != len(equations):
        raise ValueError('The number of LaTeX pages must match the number of equations.')
    for equation, math_page in zip(equations,reader.pages):
        equation.math_page = math_page


def build():
    from report_content import write_report
    parser = argparse.ArgumentParser(description='Build the report using compiled Computer Modern equations.')
    parser.add_argument('--tectonic',type=Path,help='Recompile the equation bank with this Tectonic executable.')
    parser.add_argument('--bundle',type=Path,help='Local TeX bundle containing a prepared latex.fmt.')
    args = parser.parse_args()
    if bool(args.tectonic) != bool(args.bundle):
        parser.error('--tectonic and --bundle must be provided together')

    write_report(sys.modules[__name__])
    equations = [flowable for flowable in STORY if isinstance(flowable,Equation)]
    load_equation_pages(equations,args.tectonic,args.bundle)

    pdf=OUT/'STA4020_CSI800_Final_Data_Report_v5.pdf'
    layout=io.BytesIO()
    d=Doc(layout,pagesize=A4,allowSplitting=1,keepTogetherClass=KeepHeadingWithStart)
    d.addPageTemplates(PageTemplate(id='content',frames=[Frame(M,BOTTOM,BODY,TOP-BOTTOM,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=chrome))
    d.build(STORY)
    writer=PdfWriter(clone_from=layout)
    for equation in equations:
        page_index,x,y=equation.placement
        writer.pages[page_index].merge_transformed_page(equation.math_page,Transformation().translate(x,y))
    with pdf.open('wb') as stream:
        writer.write(stream)
    r=PdfReader(pdf)
    meta={'pdf':pdf.name,'page_count':len(r.pages),'headings':HEADINGS,'equations':NE,'figures':NF,'tables':NT,'source_files':[{'path':p,'sha256':hashlib.file_digest(q.open('rb'),'sha256').hexdigest()} for p,q in sorted(USED.items())],
          'evaluation_snapshot':'2026-11-06','numerical_sources_read_only':True,
          'equation_typesetting':'LaTeX display math with Computer Modern and AMS symbols',
          'equation_pdf_sha256':hashlib.sha256((HERE/'equations_cm.pdf').read_bytes()).hexdigest()}
    (HERE/'report_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'{len(r.pages)} pages; {NE} equations; {NT} tables; {NF} figures: {pdf}')

if __name__=='__main__':build()
