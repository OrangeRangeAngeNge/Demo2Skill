"""Run-local Markdown skill lookup; append new experience only after reconstruction completes."""
from pathlib import Path
import re
import json
import math
from collections import Counter
import shutil
import tempfile


CATEGORIES = {
    'mechanisms': 'Mechanical Motion', 'part-coupling': 'Multi-Part Coupling',
    'object-interaction': 'Object Interaction', 'physical-effects': 'Physical Effects',
    'deformables': 'Deformable Materials', 'general': 'General',
}


def tokens(text):
    """English words plus Chinese characters/bigrams; no tokenizer dependency."""
    result=[]
    for word in re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]+',text.lower()):
        if '\u4e00'<=word[0]<='\u9fff':result.extend(word);result.extend(word[i:i+2] for i in range(len(word)-1))
        else:result.append(word)
    return result


def search(library, query, top_k=5, category=None):
    """BM25(k1=1.5,b=.75) over name, description, tags and skill text."""
    if top_k<1:raise ValueError('top_k must be positive')
    data=json.loads((Path(library)/'bm25.json').read_text());documents=data['documents'];n=len(documents);hits=[];terms=set(tokens(query))
    for document in documents:
        if category and category not in document['categories']:continue
        score=0.
        for term in terms:
            tf=document['tf'].get(term,0)
            if not tf:continue
            df=data['df'][term];idf=math.log(1+(n-df+.5)/(df+.5))
            score+=idf*tf*2.5/(tf+1.5*(.25+.75*document['length']/max(data['avgdl'],1)))
        if score>0:hits.append(dict({k:v for k,v in document.items() if k not in ('tf','length')},score=round(score,6)))
    return sorted(hits,key=lambda hit:(-hit['score'],hit['name']))[:top_k]


def index(library):
    """Rebuild human categories and a compact BM25 index from the same skill snapshot."""
    library=Path(library);groups={key:[] for key in CATEGORIES};documents=[];frequency=Counter()
    for source in sorted(library.glob('*/SKILL.md')):
        text=source.read_text();header=text.split('---',2)
        if len(header)!=3:continue
        def field(key):
            match=re.search(r'^ *'+key+r': *([^\n]+)',header[1],re.M)
            return match.group(1).strip().strip('"'+"'") if match else ''
        categories=[c.strip() for c in field('categories').split(',') if c.strip() in groups] or ['general']
        def cell(value):return value.replace('|','/').replace('\n',' ')
        row=f"| [{source.parent.name}]({source.parent.name}/SKILL.md) | {cell(field('description'))} | {cell(field('tags'))} |"
        for category in dict.fromkeys(categories):groups[category].append(row)
        counts=Counter(tokens(text));frequency.update(counts.keys())
        documents.append(dict(name=source.parent.name,path=str(source.relative_to(library)),description=field('description'),
                              categories=categories,tags=field('tags'),tf=dict(counts),length=sum(counts.values())))
    lines=['# Reconstruction Skill Index', '', 'Auto-generated from SKILL.md description, metadata.categories, and metadata.tags. Locate candidate entries by category and tags before reading details; an empty category does not indicate missing capability.', '']
    for key,label in CATEGORIES.items():
        lines += [f'## {label} ({key})', '', '| Skill | Use Case | Tags |', '| --- | --- | --- |', *(groups[key] or ['| No entries yet | | |']), '']
    library.mkdir(parents=True,exist_ok=True)
    data=dict(version=1,documents=documents,df=dict(frequency),avgdl=sum(d['length'] for d in documents)/max(1,len(documents)))
    for name,content in [('INDEX.md','\n'.join(lines)),('bm25.json',json.dumps(data,ensure_ascii=False))]:
        with tempfile.NamedTemporaryFile(mode='w',dir=library,prefix='.index-',delete=False) as output:
            output.write(content);temporary=Path(output.name)
        temporary.replace(library/name)
    return library/'INDEX.md'


def stage(work, library):
    work,library=Path(work),Path(library)
    (work/'reconstruction_skills').mkdir(exist_ok=True)
    (work/'skill_updates').mkdir(exist_ok=True)
    names=[]
    for source in sorted(library.glob('*/SKILL.md')):
        target=work/'reconstruction_skills'/source.parent.name/'SKILL.md'
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);names.append(source.parent.name)
    index(work/'reconstruction_skills')
    return names


def publish(work, library):
    work,library=Path(work),Path(library)
    result=dict(added=[],existing=[],rejected=[])
    for source in sorted((work/'skill_updates').glob('*/SKILL.md')):
        name=source.parent.name
        if source.is_symlink() or source.parent.is_symlink() or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',name) or len(name)>64:
            result['rejected'].append(name);continue
        text=source.read_text()
        header=text.split('---',2)
        if len(header)!=3 or header[0].strip() or not re.search(r'^name:\s*'+re.escape(name)+r'\s*$',header[1],re.M) or not re.search(r'^description:\s*\S.+$',header[1],re.M):
            result['rejected'].append(name);continue
        target=library/name/'SKILL.md'
        target.parent.mkdir(parents=True,exist_ok=True)
        try:
            with target.open('x') as output:output.write(text)
            result['added'].append(name)
        except FileExistsError:
            result['existing'].append(name)  # Preserve the existing skill, including concurrent additions.
    index(library)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Search reconstruction skills with local BM25')
    parser.add_argument('query');parser.add_argument('--library',type=Path,default=Path('reconstruction_skills'))
    parser.add_argument('--top-k',type=int,default=5);parser.add_argument('--category',choices=list(CATEGORIES))
    args=parser.parse_args()
    print(json.dumps(search(args.library,args.query,args.top_k,args.category),ensure_ascii=False,indent=2))
