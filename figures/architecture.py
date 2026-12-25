from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as C
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
for k,f in [('R','DejaVuSans'),('B','DejaVuSans-Bold')]:
 pdfmetrics.registerFont(TTFont(k,'/usr/share/fonts/truetype/dejavu/'+f+'.ttf'))
w,h=540,355
c=Canvas('figures/avito_architecture.pdf',pagesize=(w,h))
c.setTitle('Paired models for Avito deal probability')
navy='#182f46';teal='#00695f';blue='#365e89';gray='#455869'
def txt(x,y,t,size=10,b=False,col=navy):
 c.setFillColor(C(col));c.setFont('B' if b else 'R',size);c.drawCentredString(x,h-y,t)
def box(x,y,w,h1,fill,border=None):
 c.setFillColor(C(fill));c.setStrokeColor(C(border or fill));c.roundRect(x,h-y-h1,w,h1,4,fill=1,stroke=int(bool(border)))
def arrow(x,y,b):
 c.setStrokeColor(C(gray));c.setLineWidth(1.2);c.line(x,h-y,x,h-b+4)
 p=c.beginPath();p.moveTo(x-3.3,h-b+6);p.lineTo(x+3.3,h-b+6);p.lineTo(x,h-b);p.close();c.setFillColor(C(gray));c.drawPath(p,fill=1,stroke=0)
txt(270,15,'Inputs used by both models',12,True)
for x,t,l,n in [(5,'Listing attributes','8 categories + 4 values','68 features'),(184,'Title and description','Frozen MiniLM','384 features'),(363,'Image controls','Image class + 5 measures','13 features')]:
 box(x,27,172,61,'#edf3f9')
 txt(x+86,44,t,10,True);txt(x+86,61,l,9.7);txt(x+86,78,n,10,True,blue)
 arrow(x+86,88,103)
box(5,104,530,29,navy)
txt(270,122.5,'465 shared input features per listing',11,True,'#ffffff')
for x,t,feat,clr,bg in [(5,'Baseline','512 zeros',blue,'#edf3f9'),(276,'With CLIP','512 features from frozen CLIP',teal,'#e4f3ee')]:
 a=x+129.5
 arrow(a,133,150)
 box(x,151,259,51,bg,clr)
 txt(a,170,t,11,True,clr);txt(a,189,feat,10)
 arrow(a,203,221)
 box(x,222,259,78,'#ffffff',clr)
 txt(a,240,'977 inputs',10.5,True,clr);txt(a,258,'128 units · ReLU · 25% dropout',10)
 txt(a,275,'64 units · ReLU',10);txt(a,291,'1 unit · sigmoid',10)
 arrow(a,301,318)
 box(x,319,259,30,clr);txt(a,338,'Mean prediction over five seeds',10,True,'#ffffff')
c.save()
