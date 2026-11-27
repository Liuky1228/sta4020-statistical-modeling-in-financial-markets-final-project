"""Shared English / Times New Roman figure contract for current and future runs."""
import os,json,re,copy,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'output/.matplotlib_report'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.text import Text
import matplotlib.pyplot as plt

LABELS={'Equal_weight':'Equal weight','Alpha_only':'Alpha only','GARCH':'GARCH','GARCH_X':'GARCH-X',
        'GJR':'GJR','GJR_X':'GJR-X','STOCK_JEPA':'STOCK-JEPA','historical_mean':'Historical mean','linear_Ridge':'Linear Ridge'}
COLORS={'Equal_weight':'#888888','Alpha_only':'#A07836','GARCH':'#202020','GARCH_X':'#6856A0',
        'GJR':'#16856D','GJR_X':'#CB6D38','STOCK_JEPA':'#6856A0','historical_mean':'#888888','linear_Ridge':'#16856D'}
STYLES={'Equal_weight':'-','Alpha_only':'-','GARCH':'-','GARCH_X':'-','GJR':'--','GJR_X':'-.'}
AUDITS=[]

def apply_style():
    for name in ('times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf'):
        p=Path('C:/Windows/Fonts')/name
        if p.exists():font_manager.fontManager.addfont(str(p))
    found=font_manager.findfont(font_manager.FontProperties(family='Times New Roman'),fallback_to_default=False)
    if font_manager.FontProperties(fname=found).get_name()!='Times New Roman':raise RuntimeError('Times New Roman is required')
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.titlesize':13,'axes.labelsize':11,
       'figure.titlesize':16,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,
       'text.color':'#171717','axes.labelcolor':'#171717','axes.edgecolor':'#444444',
       'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
       'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
       'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,
       'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
       'mathtext.bf':'Times New Roman:bold','axes.unicode_minus':False,'savefig.dpi':300})
    return found

def polish(ax):
    ax.grid(axis='y',color='#E7E7E7',lw=.6);ax.set_axisbelow(True)

def save_figure(fig,prefix,dpi=300,export_panels=True,panel_context=None,panel_directory=None,panel_names=None,panel_note=None):
    prefix=Path(prefix).with_suffix('');prefix.parent.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw();texts=[];issues=[]
    for artist in fig.findobj(match=Text):
        value=artist.get_text()
        if not value or not artist.get_visible():continue
        family=artist.get_fontfamily();texts.append(value)
        if re.search(r'[\u3400-\u9fff]',value):issues.append('Non-English visible text: '+value)
        if family!=['Times New Roman']:issues.append('Unexpected font '+str(family)+': '+value)
    if issues:raise ValueError('\n'.join(issues[:10]))
    fig.savefig(prefix.with_suffix('.png'),dpi=dpi,bbox_inches='tight',pad_inches=.16)
    fig.savefig(prefix.with_suffix('.svg'),bbox_inches='tight',pad_inches=.16)
    record={'prefix':str(prefix),'font':'Times New Roman','language':'English','text_elements':len(texts),'issues':issues,
            'visible_text':texts,'png_dpi':dpi,'formats':['png','svg']}
    AUDITS.append(record)
    record['panels']=[]
    data_axes=[a for a in fig.axes if a.get_label()!='<colorbar>']
    if export_panels and len(data_axes)>1:
        import matplotlib.dates as mdates
        directory=Path(panel_directory) if panel_directory else prefix.parent/(prefix.name+'_panels')
        directory.mkdir(parents=True,exist_ok=True)
        context=panel_context or (fig._suptitle.get_text() if fig._suptitle is not None else prefix.name.replace('_',' ').title())
        notes=[t.get_text() for t in fig.texts if t.get_visible() and t is not fig._suptitle and t.get_position()[1]<.12]
        if panel_note:notes.append(panel_note)
        shared_xlabel=next((a.get_xlabel() for a in reversed(data_axes) if a.get_xlabel()),'')
        for i,original in enumerate(data_axes):
            clone=copy.deepcopy(fig);clone.set_layout_engine(None);clone.set_size_inches(11.5,6.4)
            selected=clone.axes[fig.axes.index(original)]
            for other in list(clone.axes):
                if other is not selected:clone.delaxes(other)
            legend_data=[]
            for legend in list(clone.legends):
                legend_data.append((list(legend.legend_handles),[t.get_text() for t in legend.get_texts()]))
            # A deep-copied legend can retain its original removal callback.
            # Replace the cloned figure's list without invoking that callback.
            clone.legends.clear()
            for t in list(clone.texts):t.set_visible(False)
            panel_title=original.get_title() or original.get_ylabel() or f'Panel {i+1}'
            selected.set_title('');selected.set_position([.12,.29 if legend_data else .25,.85,.53 if legend_data else .57])
            selected.tick_params(axis='x',which='both',labelbottom=True)
            selected.tick_params(axis='y',which='both',labelleft=True)
            if not selected.get_xlabel():
                formatter=selected.xaxis.get_major_formatter()
                selected.set_xlabel('Date' if isinstance(formatter,(mdates.DateFormatter,mdates.ConciseDateFormatter,mdates.AutoDateFormatter)) else shared_xlabel)
            title=clone.suptitle(textwrap.fill(context,88)+'\n'+textwrap.fill(panel_title,96),fontsize=15,y=.98)
            title.set_visible(True)
            for handles,labels in legend_data:
                clone.legend(handles,labels,ncol=min(3,len(labels)),loc='lower center',bbox_to_anchor=(.55,.16),fontsize=9)
            if notes:
                note='\n'.join(textwrap.fill(line,145) for line in '\n'.join(notes).splitlines())
                clone.text(.025,.018,note,fontsize=9,va='bottom')
            name=panel_names[i] if panel_names else f'panel_{i+1:02d}'
            child=save_figure(clone,directory/name,dpi=dpi,export_panels=False)
            child['panel_title']=panel_title;record['panels'].append(child);plt.close(clone)
    return record
