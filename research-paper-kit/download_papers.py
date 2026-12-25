#!/usr/bin/env python3
"""Download publicly available PDF candidates. Python 3.9+, no packages needed."""
import csv, re, html, sys, time, json, zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urljoin, urlparse, quote
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Papers'
MAX_BYTES=120*1024*1024

def fetch(url, limit=MAX_BYTES):
    if urlparse(url).scheme not in ('http','https'):
        raise ValueError('Not a web URL')
    req=Request(url,headers={'User-Agent':'NeuroGenesisResearchDownloader/1.0 (public academic papers)', 'Accept':'application/pdf,text/html,application/json,*/*'})
    with urlopen(req,timeout=30) as r:
        data=r.read(limit+1)
        if len(data)>limit: raise ValueError('Response too large')
        return data,r.geturl()

class PDFLinks(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='meta' and a.get('name','').lower() in ('citation_pdf_url','eprints.document_url'):
            if a.get('content'): self.links.append(a['content'])
        if tag=='a' and a.get('href'):
            h=a['href']; low=h.lower()
            if '.pdf' in low or '/pdf/' in low or low.endswith('/pdf') or '/bitstreams/' in low and low.endswith('/download'):
                self.links.append(h)

def slug(s): return re.sub(r'[^a-zA-Z0-9]+','_',s).strip('_')[:105]

def download(item):
    i,row=item
    folder=OUT/slug(row['Category']); folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{i:02d}_{row["Year"]}_{slug(row["Title"])}.pdf'
    if path.exists() and path.read_bytes()[:5]==b'%PDF-': return i,'Existing PDF',str(path.relative_to(ROOT)),row['Landing page']
    urls=[u for u in row['PDF candidates'].split(';') if u]
    landing=row['Landing page']; errors=[]; seen=set()
    def attempt(url):
        if url in seen: return None
        seen.add(url)
        try:
            data,final=fetch(url)
            if not data.startswith(b'%PDF-') or b'%%EOF' not in data[-4096:]: raise ValueError('Not a complete PDF')
            path.write_bytes(data)
            return i,'Downloaded (title not independently verified)',str(path.relative_to(ROOT)),final
        except Exception as e:
            errors.append(f'{url}: {str(e)[:120]}'); return None
    for url in urls:
        result=attempt(url)
        if result: return result
    try:
        # Look for publisher-declared PDF links on public landing pages.
        data,final=fetch(landing,8*1024*1024)
        if data.startswith(b'%PDF-') and b'%%EOF' in data[-4096:]:
            path.write_bytes(data); return i,'Downloaded (title not independently verified)',str(path.relative_to(ROOT)),final
        parser=PDFLinks(); parser.feed(data.decode('utf-8','replace'))
        for url in list(dict.fromkeys(urljoin(final,x) for x in parser.links))[:4]:
            result=attempt(url)
            if result: return result
    except Exception as e: errors.append(str(e)[:120])
    # Europe PMC exposes public full-text links for some biomedical articles.
    match=re.search(r'/articles/(PMC\d+)',landing)
    if match:
        result=attempt('https://europepmc.org/articles/'+match.group(1)+'?pdf=render')
        if result: return result
    return i,'Manual download needed', ' | '.join(errors)[:1000],landing

def main():
    rows=list(csv.DictReader((ROOT/'papers.tsv').open(encoding='utf-8'),delimiter='\t'))
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(download,enumerate(rows,1)):
            results.append(result); print(f'[{result[0]:02d}/{len(rows)}] {result[1]}: {rows[result[0]-1]["Title"]}',flush=True)
    log=ROOT/'download_report.tsv'
    with log.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(['ID','Title','Status','File or errors','Source']);
        for i,status,detail,url in results: w.writerow([i,rows[i-1]['Title'],status,detail,url])
    count=sum(r[1].startswith(('Downloaded','Existing')) for r in results)
    archive=ROOT/'NeuroGenesis_Downloaded_Papers.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*.pdf'): z.write(p,p.relative_to(ROOT))
        for name in ['paper_index.html','papers.tsv','download_report.tsv']: z.write(ROOT/name,name)
    print(f'\n{count}/{len(rows)} PDFs available. ZIP: {archive}\nSee download_report.tsv for missing items. Check PDF titles against the index.')
if __name__=='__main__': main()
