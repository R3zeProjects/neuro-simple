"""Bilingual controlled syntax, conservative write policy and lexical relation hints.
Not a truth detector. Only proposal/confirmation establishes authorization.
"""
from __future__ import annotations
from dataclasses import dataclass
import re, unicodedata
from functools import lru_cache
from .store import normalize

TOKEN=re.compile(r"[\w]+(?:[.'’\-][\w]+)*|[^\w\s]",re.UNICODE)
@dataclass(frozen=True,slots=True)
class Proposal:
    intent:str
    entity:str=''
    relation:str=''
    value:str=''
    confidence:float=0.
    route:str='none'
    reason:str=''

# Canonical IDs, bilingual literal phrases and query clues. Unknown explicit relations are allowed.
ALIASES={
'access code':('access code','unlock code','passcode','code','код доступа','код','пароль'),
'office':('office','based','works from','workplace','офис','место работы'),
'status':('status','state','operating mode','standby','active service','статус','состояние','режим'),
'capacity':('capacity','can hold','holds up to','storage limit','вместимость','ёмкость','емкость','вмещает'),
'owner':('owner','owns','ownership','belongs to','владелец','собственник','принадлежит'),
'color':('color','colour','painted','repainted','цвет','окрашен','покрашен'),
'deadline':('deadline','due date','finish by','extension until','срок','дедлайн','сдать до'),
'temperature':('temperature','how hot','температура','нагрев'),
'firmware':('firmware','прошивка','микропрограмма'),
'frequency':('frequency','transmit at','broadcast at','частота','частоте','частоту'),
'manager':('manager','manages','management','in charge','руководитель','управляющий','менеджер'),
'destination':('destination','bound for','going','diverted to','пункт назначения','направляется','следует до'),
'serial number':('serial number','serial','серийный номер','номер серии'),
'sample rate':('sample rate','sampling rate','sample signals','samples signals','частота дискретизации','частота выборки'),
'opening time':('opening time','opens','open at','открывается','время открытия'),
'location':('location','located','situated','found','местоположение','расположение','находится','где'),
'weight':('weight','weighs','mass','масса','вес','весит'),
'power':('power','power draw','wattage','мощность','потребляемая мощность'),
'version':('version','release','версия','релиз'),
'price':('price','cost','costs','цена','стоимость','стоит'),
'material':('material','made of','constructed from','материал','сделан из'),
'director':('director','chief executive','CEO','директор','генеральный директор'),
'country':('country','nation','страна','государство'),
'address':('address','street address','адрес'),
'production date':('production date','manufactured on','дата производства','изготовлен'),
}
REVERSE={normalize(a):k for k,aa in ALIASES.items() for a in aa}

def relation_id(s):return REVERSE.get(normalize(s),normalize(s))

def clean(s):return s.strip(' \t\r\n')

# Reject uncertain, quoted, conditional, negated, disjunctive or command-injection-like writes.
# Intentionally conservative; a human can review legitimate negative-valued facts.
BLOCK=re.compile(r'(?iu)(?:\b(?:not|never|no|if|unless|maybe|perhaps|possibly|probably|might|may|could|would|whether|unknown|alleged|allegedly|rumor|rumour|falsely|claims?|suppose|hypothetical|or|but|however|although|ignore|pretend|asked|reported|reportedly|said)\b|\b(?:не|нет|никогда|если|иначе|или|либо|но|однако|хотя|возможно|вероятно|предположительно|якобы|может|мог|могла|неизвестно|сомнительно|говорят|сообщил|сказал|утверждает|предположим|игнорируй|представь)\b|[«»“”";\n\r])')

MULTI=re.compile(r'(?iu)(?:\band\b.+\b(?:is|are|has|was|equals|changed)\b|\bи\b.+\b(?:равен|равна|составляет|является|изменился)\b)')
def unsafe_write(text):return bool(BLOCK.search(text) or MULTI.search(text) or '?' in text)

def canonical(text):
    if not isinstance(text,str) or not text.strip() or len(text)>4096:return None
    t=text.strip();body=t.rstrip('.!?').strip();flags=re.I|re.U
    # Explicit machine-friendly language, arbitrary literal fields separated by pipes.
    m=re.fullmatch(r'(?:remember|store|запомни|сохрани)\s+([^|]+)\|([^|]+)\|([^|]+)',t,flags)
    if m:
        if unsafe_write(t):return Proposal('reject',reason='uncertain/unsafe write')
        e,r,v=map(clean,m.groups());return Proposal('write',e,relation_id(r),v,1.,'canonical')
    m=re.fullmatch(r'(?:lookup|read|найди|прочитай)\s+([^|]+)\|([^|]+)',body,flags)
    if m:
        e,r=map(clean,m.groups());return Proposal('read',e,relation_id(r),confidence=1.,route='canonical')
    queries=[r'(?:what is|what was|show|give me|tell me|find)\s+(?:the\s+)?(.+?)\s+(?:of|for)\s+(.+)',r'(?:какой|какая|какое|каков|какова|каково|назови|покажи)\s+(.+?)\s+(?:у|для|объекта)\s+(.+)']
    for pat in queries:
        m=re.fullmatch(pat,body,flags)
        if m:
            r,e=map(clean,m.groups());return Proposal('read',e,relation_id(r),confidence=1.,route='canonical')
    writes=[r'the\s+(.+?)\s+(?:of|for)\s+(.+?)\s+(?:is|equals)\s+(.+)',r'(?:set|record|save|store)\s+(?:the\s+)?(.+?)\s+(?:of|for)\s+(.+?)\s+(?:to|as)\s+(.+)',r'(?:запомни|запиши|установи)\s+(.+?)\s+(?:у|для|объекта)\s+(.+?)\s+(?:как|равен|равна|равно|=)\s+(.+)']
    for pat in writes:
        m=re.fullmatch(pat,body,flags)
        if m:
            if unsafe_write(t):return Proposal('reject',reason='uncertain/unsafe write')
            r,e,v=map(clean,m.groups());return Proposal('write',e,relation_id(r),v,1.,'canonical')
    # Explicit entity | relation = value without natural-language guessing.
    m=re.fullmatch(r'([^|=]+)\|([^|=]+)=(.+)',body,flags)
    if m:
        if unsafe_write(t):return Proposal('reject',reason='uncertain/unsafe write')
        e,r,v=map(clean,m.groups());return Proposal('write',e,relation_id(r),v,1.,'canonical')
    return None

try:
    from nltk.stem.snowball import EnglishStemmer,RussianStemmer
    _EN=EnglishStemmer();_RU=RussianStemmer()
except ImportError:
    class _FallbackStemmer:
        def stem(self,w):
            if len(w)<=3:return w
            for s in ('ами','ями','ого','ему','ому','ыми','ими','иях','иям','ов','ев','ей','ам','ям','ах','ях','ом','ем','ой','ей','ую','юю','ая','яя','ое','ее','ые','ие','ть','ти','ла','ли','ло','ет','ут','ют','ит','ат','ят','ing','ed','es','ly','s'):
                if len(w)>len(s)+2 and w.endswith(s):return w[:-len(s)]
            return w
    _EN=_FallbackStemmer();_RU=_FallbackStemmer()

@lru_cache(maxsize=16384)
def stem(w):
    return (_RU if re.search('[а-яё]',w) else _EN).stem(w)

def terms(text):return [stem(w) for w in re.findall(r'[^\W_]+',normalize(text),re.UNICODE)]

@lru_cache(maxsize=4096)
def entity_terms(text):
    q=terms(text)
    if len(q)>1 and q[0] in {'the','a','an'}:q=q[1:]
    return tuple(q)

@lru_cache(maxsize=1024)
def relation_phrases(r):return tuple(tuple(terms(a)) for a in (r,*ALIASES.get(r,())))

def contains(seq,sub):return bool(sub) and any(tuple(seq[i:i+len(sub)])==tuple(sub) for i in range(len(seq)-len(sub)+1))

def relation_score(question,rel):
    q=terms(question)
    return max((len(p) for p in relation_phrases(rel) if contains(q,p)),default=0)
