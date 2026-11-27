"""Typeset the complete prior response, preserving all wording and table cells."""
import html
import json
from pathlib import Path
import re

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY,TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate,CondPageBreak,Flowable,Frame,HRFlowable,KeepTogether,PageTemplate,Paragraph,Spacer,Table,TableStyle

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp/pdfs/时间窗口设计_完整原文.md'
OUT=ROOT/'output/pdf/STA4020_项目时间窗口设计_完整原文.pdf'
QA=ROOT/'tmp/pdfs/window_design_qa.json'

pdfmetrics.registerFont(TTFont('Body','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('BodyBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='Body',boldItalic='BodyBold')
pdfmetrics.registerFont(TTFont('Latin','C:/Windows/Fonts/calibri.ttf'))

W,H=A4
MARGIN=18.5*mm
WIDTH=W-2*MARGIN

BODY=ParagraphStyle('Body',fontName='Body',fontSize=10.3,leading=17.5,spaceAfter=7.5,
    alignment=TA_JUSTIFY,wordWrap='CJK',textColor=colors.black,splitLongWords=False,allowWidows=0,allowOrphans=0)
LEAD=ParagraphStyle('Lead',parent=BODY,fontSize=11.6,leading=20.5,spaceAfter=13)
INTRO=ParagraphStyle('Intro',parent=BODY,keepWithNext=True,spaceBefore=3)
BULLET=ParagraphStyle('Bullet',parent=BODY,leftIndent=13,firstLineIndent=0,bulletIndent=1,
    bulletFontName='Body',bulletFontSize=9,spaceAfter=3.8)
CELL=ParagraphStyle('Cell',fontName='Body',fontSize=9.1,leading=14.7,wordWrap='CJK',alignment=TA_LEFT,
    textColor=colors.black,splitLongWords=False)
HEAD=ParagraphStyle('Head',parent=CELL,fontName='BodyBold')

def markup(s):
    value=html.escape(s)
    value=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',value)
    value=value.replace(r'\(t-125,\ldots,t\)','<font name="Times-Italic">t</font>-125,…,<font name="Times-Italic">t</font>')
    value=value.replace(r'\(h_{i,t}\)','<font name="Times-Italic">h</font><sub>i,t</sub>')
    return value

def plain(s):
    return s.replace('**','').replace(r'\(t-125,\ldots,t\)','t-125,…,t').replace(r'\(h_{i,t}\)','hi,t')

class Equation(Flowable):
    def __init__(self):
        super().__init__()
        self.width=WIDTH
        self.height=63
        self.spaceAfter=7
    def draw(self):
        c=self.canv
        x=(WIDTH-205)/2
        y=26
        c.setFillColor(colors.black)
        c.setFont('Times-Italic',16)
        c.drawString(x,y,'Y')
        c.setFont('Times-Roman',9)
        c.drawString(x+11,y+7,'21')
        c.drawString(x+10,y-6,'i,t')
        c.setFont('Times-Roman',15)
        c.drawString(x+37,y,'=')
        left=x+64
        length=86
        for baseline,sub in [(y+16,'i,t+22'),(y-15,'i,t+1')]:
            center=left+length/2
            c.setFont('Times-Italic',16)
            c.drawString(center-21,baseline,'C')
            c.setFont('Times-Roman',9)
            c.drawString(center-9,baseline+7,'adj')
            c.drawString(center-9,baseline-5,sub)
        c.setLineWidth(.65)
        c.line(left,y+6,left+length,y+6)
        c.setFont('Times-Roman',15)
        c.drawString(left+length+13,y,'- 1.')

class Document(BaseDocTemplate):
    def afterFlowable(self,flowable):
        if isinstance(flowable,Paragraph):
            self.paragraph_pages.append({'page':self.page,'text':flowable.getPlainText()})

def footer(c,doc):
    c.saveState()
    c.setFillColor(colors.black)
    c.setFont('Latin',8.5)
    c.drawCentredString(W/2,11*mm,str(doc.page))
    c.restoreState()

def parse(text):
    lines=text.splitlines()
    blocks=[]
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1
            continue
        if line=='---':
            blocks.append(('rule',None));i+=1
        elif line==r'\[':
            formula=[]
            i+=1
            while i<len(lines) and lines[i].strip()!=r'\]':
                formula.append(lines[i]);i+=1
            blocks.append(('formula','\n'.join(formula)));i+=1
        elif line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',x) for x in cells):
                    rows.append(cells)
                i+=1
            blocks.append(('table',rows))
        elif line.startswith('- '):
            blocks.append(('bullet',line[2:]));i+=1
        else:
            para=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('|','- ',r'\[')) and lines[i].strip()!='---':
                para.append(lines[i].strip());i+=1
            blocks.append(('paragraph',' '.join(para)))
    return blocks

def table(rows):
    n=len(rows[0])
    if n==2:
        widths=[WIDTH*.5,WIDTH*.5]
    elif n==4:
        widths=[WIDTH*.28,WIDTH*.31,WIDTH*.19,WIDTH*.22]
    elif rows[0][0]=='时间范围':
        widths=[WIDTH*.25,WIDTH*.23,WIDTH*.52]
    elif rows[0][0]=='环节':
        widths=[WIDTH*.23,WIDTH*.46,WIDTH*.31]
    else:
        widths=[WIDTH*.30,WIDTH*.35,WIDTH*.35]
    cells=[[Paragraph(markup(s),HEAD if r==0 else CELL) for s in row] for r,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1,splitByRow=True)
    t.setStyle(TableStyle([
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('LINEABOVE',(0,0),(-1,0),1.0,colors.black),
        ('LINEBELOW',(0,0),(-1,0),.55,colors.black),
        ('LINEBELOW',(0,-1),(-1,-1),.85,colors.black),
    ]))
    return t

def normalize(s):
    return re.sub(r'\s+','',s)

def main():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    blocks=parse(SOURCE.read_text('utf-8'))
    story=[]
    expected=[]
    consumed=set()
    for index,(kind,content) in enumerate(blocks):
        if index in consumed:
            continue
        if kind=='rule':
            story.extend([Spacer(1,13),CondPageBreak(100)])
        elif kind=='formula':
            story.append(Equation())
        elif kind=='table':
            story.extend([KeepTogether([table(content)]),Spacer(1,10)])
            expected.extend(plain(s) for row in content for s in row)
        elif kind=='bullet':
            story.append(Paragraph(markup(content),BULLET,bulletText='•'))
            expected.append(plain(content))
        else:
            next_kind=blocks[index+1][0] if index+1<len(blocks) else None
            style=LEAD if index==0 else INTRO if content.endswith('：') or next_kind=='table' else BODY
            paragraph=Paragraph(markup(content),style)
            if next_kind=='table':
                rows=blocks[index+1][1]
                story.extend([KeepTogether([paragraph,table(rows)]),Spacer(1,10)])
                consumed.add(index+1)
                expected.extend(plain(s) for row in rows for s in row)
            else:
                story.append(paragraph)
            expected.append(plain(content))
    doc=Document(str(OUT),pagesize=A4,leftMargin=MARGIN,rightMargin=MARGIN,topMargin=18*mm,bottomMargin=18*mm,
        title='STA4020 项目时间窗口设计（完整原文）',author='STA4020 Project',allowSplitting=True)
    doc.paragraph_pages=[]
    frame=Frame(MARGIN,18*mm,WIDTH,H-36*mm,id='body',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id='main',frames=frame,onPage=footer))
    doc.build(story)
    reader=PdfReader(OUT)
    text='\n'.join(p.extract_text() or '' for p in reader.pages)
    compact=normalize(text)
    absent=[s for s in expected if normalize(s) not in compact]
    assert not absent,absent
    ordered=[]
    for kind,content in blocks:
        if kind in {'paragraph','bullet'}:
            ordered.append(plain(content))
        elif kind=='table':
            ordered.extend(plain(s) for row in content for s in row)
    cursor=0
    for value in ordered:
        position=compact.find(normalize(value),cursor)
        assert position>=0,('Text order mismatch',value)
        cursor=position+len(normalize(value))
    assert '\ufffd' not in text
    assert sum(1 for kind,_ in blocks if kind=='formula')==1
    assert 'i,t+22' in compact and 'i,t+1' in compact
    QA.write_text(json.dumps({'output':str(OUT),'pages':len(reader.pages),'source_blocks':len(blocks),
      'text_and_table_cells_checked':len(expected),'missing_text_blocks':absent,'formula_count':1,
      'all_text_and_table_cells_in_source_order':True,
      'page_text_lengths':[len(p.extract_text() or '') for p in reader.pages],
      'paragraph_pages':doc.paragraph_pages},ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps({'output':str(OUT),'pages':len(reader.pages),'text_and_table_cells_checked':len(expected),'missing_text_blocks':0},ensure_ascii=False))

if __name__=='__main__':
    main()
