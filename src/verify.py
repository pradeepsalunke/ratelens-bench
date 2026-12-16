"""Frozen, record-aware arithmetic and reason checks. No benchmark IDs or labels."""
import re
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation

# One concept and one state for each entry. This is a lexical comparator, not a causal model.
CUES = {
    "festival": (r'festival|street fair|carnival', r'scheduled|announced|confirmed|opening|proceeding|approved|planned|on track', r'cancel\w*|called off|withdrawn|scrapped|postpon\w*'),
    "convention": (r'convention|conference|congress|summit',r'confirmed|planned|scheduled|approved|announced|proceeding',r'cancel\w*|called off|withdrawn|scrapped|postpon\w*'),
    "group": (r'group|room block|block reservation|bulk booking',r'new|confirmed|added|secured|created|signed',r'cancel\w*|released|lost|withdrawn|removed|dropped'),
    "demand": (r'demand|buyer interest|customer interest',r'higher|strong\w*|rising|increas\w*|surge\w*|grew|growth|upturn|improv\w*',r'weaker|weakening|lower|softer|softening|fall\w*|declin\w*|drop\w*|decreas\w*|slump\w*'),
    "weather": (r'weather|storm\w*|snowfall|blizzard',r'severe|wors\w*|heavy|bad|adverse|intensif\w*|approaching|hazardous',r'clear\w*|mild\w*|improv\w*|ending|passing|eas\w*|subsiding'),
    "policy": (r'policy|policies|regulation|rule change',r'new|introduc\w*|implemented|adopt\w*|enact\w*|approved|launch\w*',r'withdraw\w*|revoke\w*|revers\w*|repeal\w*|rolled back|rollback|rescinded|remov\w*'),
    "competitor": (r'competitor\w*|rival\w*|competing',r'rais\w*|higher|increas\w*|hike\w*|rise|markup',r'lower\w*|discount\w*|cut\w*|reduc\w*|drop\w*|decreas\w*'),
    "pace": (r'pace|booking velocity|order velocity|reservation speed|order speed|booking speed',r'faster|quicker|accelerat\w*|rising|stronger|increas\w*|speeding up',r'slower|slowing|decelerat\w*|weaker|falling|decreas\w*|slowdown'),
    "override": (r'override|manual adjustment',r'applied|approved|added|implemented|new|activated|entered',r'withdraw\w*|revers\w*|removed|rejected|revoked|cancel\w*|undone|rescinded|lifted'),
}
def hits(rule, text):
    return bool(re.search(r'\b(?:'+rule+r')\b',text))
def reason(text):
    text=text.lower().replace('-',' ')
    if hits(r'not|no|never|without|might|possibly|or|unless',text):
        return None,0
    matches=[k for k,(pat,_,_) in CUES.items() if hits(pat,text)]
    if len(matches)!=1: return None,0
    k=matches[0]
    _,pos,neg=CUES[k]
    return k,int(hits(pos,text))-int(hits(neg,text))
def check_reason(phrase,record,signed=True):
    if not phrase: return True
    if not record.get("reason"): return False
    k,s=reason(phrase)
    if not k: return None
    if k!=record['category']: return False
    if not signed: return True
    if not s: return None
    return s==record['state']
def target(r):
    b,e=map(Decimal,(str(r["before"]),str(r["after"])))
    raw=(e-b)*100/b if r["unit"]=="percent" else e-b
    return raw.quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
def verdict(fields,r,signed=True):
    if fields is None:return "R"
    try:
        direction,num,unit,cause=fields
        if direction not in ("up","down") or unit not in ('USD','count','pp','percent'):return "R"
        amount=Decimal(num)
        if not amount.is_finite() or amount<0:return "R"
        actual=target(r)
        diff=(amount if direction=='up' else -amount)
        numeric=unit==r['unit'] and diff==actual
        why=check_reason(cause,r,signed)
        if why is None:return "R"
        return ('S' if why else 'U') if numeric else ('N' if why else 'B')
    except (ValueError,InvalidOperation,TypeError):return "R"
def grammar(text,r):
    """Declared English change grammar. Defer for unseen structure."""
    s=text.strip().rstrip('.').lower()
    pattern=(r'(?:the )?'+re.escape(r['metric'].lower())+
        r' (rose|increased|climbed|fell|decreased|dropped) by (\$?)(\d+(?:\.\d+)?)'
        r'( percentage points?|%)?(?: (?:because of|due to|driven by|thanks to) (.+))?')
    m=re.fullmatch(pattern,s)
    if not m:return None
    verb,dollar,num,u,phrase=m.groups()
    if dollar and u:return None
    unit='USD' if dollar else 'percent' if u=='%' else 'pp' if u else 'count'
    if phrase and re.search(r'[.$;:?!\d]',phrase):return None
    return ('up' if verb in ('rose','increased','climbed') else 'down',num,unit,phrase or '')
def extraction(raw,text):
    """Read a model response. Reject invented reason spans, do not fill absent fields."""
    s=raw.strip().strip('~' + chr(96)).strip().splitlines()
    if not s:return None
    f=[v.strip().strip('"') for v in s[0].strip('| ').split('|')]
    if len(f)!=4:return None
    sign,num,u,why=f
    if why.lower().rstrip('.') in ('none','null','n/a','-'):why=''
    why=why.rstrip('.').lower()
    if why and why not in text.lower():return None
    units={'usd':'USD','$':'USD','pp':'pp','percentage points':'pp','percent':'percent','%':'percent','count':'count'}
    return sign.lower(),num.replace(',','').strip('$% '),units.get(u.lower()),why
def judge(raw):
    m=re.fullmatch(r'\s*([SNUBR])[.!]?\s*',raw,re.I)
    return m.group(1).upper() if m else "R"

