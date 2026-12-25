from pathlib import Path
import pandas as pd,urllib.request as web,concurrent.futures as cf,re,html,io,urllib.error,time,threading
from PIL import Image
from difflib import SequenceMatcher
d=pd.read_csv('text.csv').drop_duplicates('product_num')
stop=threading.Event()
def norm(t): return re.sub(r'\W','',html.unescape(str(t))).lower()
def check(row):
 if stop.is_set():return 'stop'
 assert row.Link=='https://web.joongna.com/product/'+str(row.product_num)
 try:
  time.sleep(1)
  page=web.urlopen(row.Link,timeout=18).read().decode()
  match=re.search(r'og:image" content="(https://img2.joongna.com/media/original/[^"]+)',page)
  if not match:return 'missing'
  title=re.search(r'og:title" content="([^"]+)',page)
  if not title or not norm(row.Title) or norm(row.Title) not in norm(title[1]):return 'changed'
  raw=web.urlopen(html.unescape(match[1]),timeout=18).read(12000000)
  im=Image.open(io.BytesIO(raw));im.verify()
  Path('photos',str(row.product_num)+'.jpg').write_bytes(raw)
  return 'ok'
 except urllib.error.HTTPError as ex:
  if ex.code in (429,403):stop.set()
  return str(ex.code)
 except Exception as ex:return type(ex).__name__
Path('photos').mkdir(exist_ok=True)
with cf.ThreadPoolExecutor(4) as ex:
 for status in ex.map(check,d.sample(160,random_state=42).itertuples()):print(status,flush=True)
