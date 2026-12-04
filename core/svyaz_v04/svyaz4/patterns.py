"""Finite bilingual domain grammar. NOT an unrestricted language parser.
All accepted fields are observed spans, with documented domain normalizations.
No external facts, expected labels, or stored answers are used to parse writes.
"""
from __future__ import annotations
import re
from .language import Proposal,ALIASES,relation_id,unsafe_write
from .store import normalize

# Template fields E/V are literal spans. The relation is implied by a fixed lexical cue.
# Generic transitions additionally expose an explicit R field from a finite alias set.
RULES={
'access code':[
    r'{E} (?:now )?(?:uses|has|was assigned) {V} (?:as (?:its|his|her|the) )?(?:access code|passcode)',
    r'{E} (?:has|uses) (?:the )?(?:access code|passcode) {V}',
    r'(?:код доступа|код) {E} (?:измен[её]н на|замен[её]н на|равен|[—–-]) {V}',
    r'{E} (?:имеет|получил) (?:код доступа|код) {V}'],
'office':[
    r'{E} (?:works from|works at|is based at|is based in) {V}',
    r'{E} (?:has )?moved (?:its|his|her|the) office to {V}',
    r'{E} работает в офисе {V}',r'офис {E} (?:находится в|перенес[её]н в|[—–-]) {V}'],
'status':[
    r'{E} (?:is )?(?:currently )?(?:on |in )?{V_STATUS}',
    r'{E} (?:has )?entered {V_STATUS}',r'{E} (?:has )?switched to {V_STATUS}',
    r'(?:режим работы|состояние) {E} (?:изменил(?:ся|ось) на|[—–-]) {V_STATUS_RU}',r'{E} {V_STATUS_RU}'],
'capacity':[
    r'{E} (?:can hold|holds up to|holds|can accommodate) {V}',
    r'(?:the )?capacity (?:at|of|for) {E} (?:rose to|increased to|fell to|changed to|is now) {V}',
    r'{E} (?:вмещает|может вместить) {V}',r'(?:вместимость|[её]мкость) {E} (?:увеличилась до|снизилась до|составляет|[—–-]) {V}'],
'owner':[
    r'{V} (?:owns|is the owner of) {E}',r'{E} (?:belongs to|is owned by) {V}',
    r'ownership of {E} (?:passed to|was transferred to|belongs to) {V}',
    r'{E} (?:принадлежит|передан[ао]?) {V}',r'владелец {E} (?:[—–-]|теперь) {V}'],
'color':[
    r'{E} (?:has been painted|was painted|was repainted|is painted|is coloured|is colored) {V}',
    r'{E} (?:окрашен[ао]? в|перекрашен[ао]? в|покрашен[ао]? в) {V}',r'цвет {E} (?:[—–-]|изменился на) {V}'],
'deadline':[
    r'{E} (?:must finish by|is due by|must be completed by|is scheduled for completion by) {V}',
    r'{E} (?:has )?received an extension until {V}',
    r'(?:срок|дедлайн) {E} (?:перенес[её]н на|назначен на|[—–-]) {V}',r'{E} (?:нужно сдать до|должен быть готов до) {V}'],
'temperature':[
    r'{E} (?:is now running at|runs at|is operating at|operates at) {V_TEMP}',
    r'{E} (?:работает при температуре|нагревается до) {V}',r'температура {E} (?:составляет|достигла|[—–-]) {V}'],
'firmware':[
    r'{E} (?:is running|runs|uses|has) (?:the )?firmware {V}',
    r'(?:the )?firmware (?:installed on|of|for) {E} (?:is now|changed to|was updated to) {V}',
    r'(?:на|в) {E} (?:установлена|обновлена до|используется) прошивка {V}',r'прошивка {E} (?:обновлена до|изменена на|[—–-]) {V}'],
'frequency':[
    r'{E} (?:broadcasts at|transmits at|was retuned to|is tuned to) {V_FREQ}',
    r'{E} (?:работает на частоте|переда[её]т на частоте|(?:был[ао]?\s+)?(?:перенастроен[ао]?|переключ[её]н[ао]?)\s+на\s+частоту) {V_FREQ}',r'частот[ау] {E} (?:повысили до|снизили до|изменили на|составляет|[—–-]) {V_FREQ}'],
'manager':[
    r'{V} (?:manages|is in charge of|took over management of) {E}',r'{E} is managed by {V}',
    r'руководитель {E} (?:[—–-]|теперь) {V}',r'{V} (?:руководит|управляет) {E}'],
'destination':[
    r'{E} (?:is bound for|is headed to|was diverted to|is travelling to|is traveling to) {V}',
    r'{E} (?:направляется в|следует до|перенаправлен[ао]? в) {V}',r'пункт назначения {E} (?:измен[её]н на|[—–-]) {V}'],
'serial number':[
    r'{E} (?:now )?(?:bears|carries|has) (?:the )?serial number {V}',
    r'{E} (?:имеет|получил) серийный номер {V}',r'серийный номер {E} (?:измен[её]н на|[—–-]) {V}'],
'sample rate':[
    r'{E} (?:samples signals at|was configured to sample at|has been configured to sample at|samples at) {V_FREQ}',
    r'{E} (?:дискретизирует с частотой|производит выборку с частотой) {V_FREQ}',r'частота дискретизации {E} (?:составляет|изменена на|[—–-]) {V_FREQ}'],
'opening time':[
    r'{E} (?:will now open at|opens at|is scheduled to open at) {V}',
    r'{E} (?:теперь открывается в|открывается в|будет открываться в) {V}',r'время открытия {E} (?:перенесено на|[—–-]) {V}'],
'location':[
    r'{E} (?:lies in|is located in|is situated in|has been moved to|was relocated to) {V}',
    r'{E} (?:находится в|расположен[ао]? в|перемещ[её]н[ао]? в) {V}',r'местоположение {E} (?:[—–-]|изменено на) {V}'],
'weight':[r'{E} weighs {V_WEIGHT}',r'{E} весит {V_WEIGHT}'],
'power':[r'{E} (?:consumes|draws) {V_POWER}(?: of power)?',r'{E} потребляет {V_POWER}'],
'version':[r'{E} (?:runs version|uses version|has version) {V}',r'{E} (?:использует версию|имеет версию) {V}'],
'price':[r'{E} costs {V}',r'{E} стоит {V}'],
'material':[r'{E} (?:is made of|is constructed from) {V}',r'{E} (?:сделан[ао]? из|изготовлен[ао]? из) {V}'],
'director':[r'{E} (?:is directed by|is headed by) {V}',r'директор {E} (?:[—–-]|теперь) {V}'],
'country':[r'{E} (?:is based in the country|is registered in the country) {V}',r'{E} зарегистрирован[ао]? в стране {V}'],
'address':[r'{E} (?:has the address|is at address) {V}',r'адрес {E} (?:[—–-]|измен[её]н на) {V}'],
'production date':[r'{E} was manufactured on {V}',r'{E} изготовлен[ао]? {V}'],
}
# Only finite domain status aliases are normalized. Other values preserve case/payload.
STATUS_EN={'standby':'standby','active service':'active','active':'active','ready':'ready','offline':'offline','idle':'idle','operational':'operational','paused':'paused','maintenance':'maintenance','disabled':'disabled','enabled':'enabled'}
STATUS_RU={'готов к работе':'готов','готов':'готов','выключен':'выключен','активен':'активен','остановлен':'остановлен','в ожидании':'в ожидании','включен':'включен','включён':'включен'}
# Entity designator normalization is limited to these common grammatical forms, not proper names.
DESIGNATORS={'станции':'Станция','модуля':'Модуль','архива':'Архив','датчика':'Датчик','устройства':'Устройство','системы':'Система','объекта':'Объект','проекта':'Проект','установки':'Установка','мотора':'Мотор','двигателя':'Двигатель','узла':'Узел','шлюза':'Шлюз','сервера':'Сервер','роутера':'Роутер','контура':'Контур'}
FIELD=r'[^\n;!?|]{1,256}?'
NUM=r'[+-]?\d+(?:[.,]\d+)?\s*'
UNITS={'V_TEMP':NUM+r'(?:degrees(?:\s+[CF])?|°[CFС]|[CFС]|градус(?:ов|а)?|°) ', 'V_FREQ':NUM+r'(?:[kmg]?hz|[кмг]?гц)', 'V_WEIGHT':NUM+r'(?:kg|g|tons?|grams?|кг|г|тонн(?:ы)?|грамм(?:ов)?)','V_POWER':NUM+r'(?:kw|mw|w|watts?|квт|мвт|вт|ватт(?:ов)?)'}
UNITS['V_TEMP']=UNITS['V_TEMP'].strip()

def _status_expr(d):return '(?:'+'|'.join(re.escape(x) for x in sorted(d,key=len,reverse=True))+')'

def _compile(s):
    # Replace placeholders without touching regular-expression quantifiers.
    fields={'E':f'(?P<entity>{FIELD})','V':f'(?P<value>{FIELD})','V_STATUS':f'(?P<value>{_status_expr(STATUS_EN)})','V_STATUS_RU':f'(?P<value>{_status_expr(STATUS_RU)})'}
    fields.update({k:f'(?P<value>{v})' for k,v in UNITS.items()})
    s=re.sub(r'\{([A-Z_]+)\}',lambda m:fields[m[1]],s)
    return re.compile('^(?:'+s+')$',re.I|re.U)
COMPILED=[(rel,_compile(s)) for rel,forms in RULES.items() for s in forms]
# Longer aliases first, so frequency and sampling frequency remain separate.
ALIASES_RX='|'.join(re.escape(a) for a in sorted({a for aa in ALIASES.values() for a in aa},key=len,reverse=True))
GENERIC=[re.compile(r'^(?:the )?(?P<relation>'+ALIASES_RX+r') (?:of|for|at|assigned to) (?P<entity>'+FIELD+r') (?:has changed to|changed to|rose to|fell to|increased to|decreased to|was set to|is now|was updated to) (?P<value>'+FIELD+r')$',re.I|re.U)]

def _entity(s):
    s=s.strip();s=re.sub(r'^the\s+','',s,flags=re.I);parts=s.split(maxsplit=1)
    if len(parts)==2 and parts[0].casefold() in DESIGNATORS:s=DESIGNATORS[parts[0].casefold()]+' '+parts[1]
    return s

def _value(s,rel):
    s=s.strip()
    if rel in ('office','owner','manager','location','destination'):s=re.sub(r'^the\s+','',s,flags=re.I)
    if rel=='status':return STATUS_EN.get(normalize(s),STATUS_RU.get(normalize(s),s))
    return s

def controlled_pattern(text):
    """Return a unique, syntactically supported candidate; abstain on ambiguity.
    Confidence 1 here means syntax match, not calibrated truth probability.
    """
    if not isinstance(text,str) or not text.strip() or len(text)>512 or unsafe_write(text):return None
    body=text.strip();body=body[:-1].rstrip() if body.endswith('.') else body
    # Long prose or clauses are not handled by this grammar.
    if any(c in body for c in (';',':','\n','\r','?','!')) or len(body.split())>32:return None
    results={}
    for rel,rx in COMPILED:
        m=rx.fullmatch(body)
        if m:
            e=_entity(m['entity']);v=_value(m['value'],rel)
            if not e or not v or len(e.split())>8 or len(v.split())>12:continue
            # Avoid ambiguous one-word subject made solely of punctuation/numbers.
            if not any(ch.isalpha() for ch in e):continue
            results[(normalize(e),rel,v)]=(e,rel,v)
    for rx in GENERIC:
        m=rx.fullmatch(body)
        if m:
            r=relation_id(m['relation']);e=_entity(m['entity']);v=_value(m['value'],r)
            if e and v and len(e.split())<=8 and len(v.split())<=12:results[(normalize(e),r,v)]=(e,r,v)
    if len(results)==1:
        e,r,v=next(iter(results.values()));return Proposal('write',e,r,v,1.,'pattern')
    return None
