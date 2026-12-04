"""Generated supervision; no legacy test facts, test questions, or Lee annotations.
Train/validation/test use disjoint random identities and template families.
"""
from __future__ import annotations
import random,re
from .language import ALIASES,TOKEN
from .neural import RELATIONS,ROLE
# Each pair contains observation and query template. Relation-specific cues are general lexical knowledge.
EN={
'access code':('{E} has the passcode {V}.','Which passcode belongs to {E}?'),
'office':('{E} is based at {V}.','Where does {E} work?'),
'status':('The current state of {E} is {V}.','What state is {E} in?'),
'capacity':('{E} holds up to {V}.','What is the storage limit of {E}?'),
'owner':('{E} belongs to {V}.','Who is the owner of {E}?'),
'color':('{E} is painted {V}.','Which color does {E} have?'),
'deadline':('The due date for {E} is {V}.','When is {E} due?'),
 'temperature':('The measured temperature of {E} is {V}.','What temperature was measured for {E}?'),
 'firmware':('{E} has firmware {V} installed.','Which firmware does {E} use?'),
 'frequency':('{E} transmits at {V}.','What frequency is used by {E}?'),
 'manager':('{E} is managed by {V}.','Who manages {E}?'),
 'destination':('{E} is headed to {V}.','Where is {E} headed?'),
 'serial number':('{E} carries serial number {V}.','Which serial number identifies {E}?'),
 'sample rate':('The sampling rate of {E} is {V}.','At what rate does {E} sample signals?'),
 'opening time':('{E} opens at {V}.','At what time does {E} open?'),
 'location':('{E} is situated in {V}.','Where is {E} located?'),
 'weight':('{E} weighs {V}.','How much does {E} weigh?'),
 'power':('{E} consumes {V} of power.','How much power does {E} consume?'),
 'version':('The release version of {E} is {V}.','Which version of {E} is installed?'),
 'price':('{E} costs {V}.','How much does {E} cost?'),
 'material':('{E} is made of {V}.','What material is {E} made of?'),
 'director':('{E} is directed by {V}.','Who directs {E}?'),
 'country':('{E} is based in the country {V}.','Which country is {E} in?'),
 'address':('The street address of {E} is {V}.','What is the address of {E}?'),
 'production date':('{E} was manufactured on {V}.','When was {E} manufactured?'),
}
RU={
 'access code':('У {E} код доступа {V}.','Какой код доступа имеет {E}?'),
 'office':('{E} работает в офисе {V}.','Где работает {E}?'),
 'status':('Текущее состояние {E} — {V}.','В каком состоянии {E}?'),
 'capacity':('{E} вмещает {V}.','Какова вместимость {E}?'),
 'owner':('Владелец объекта {E} — {V}.','Кто владеет объектом {E}?'),
 'color':('{E} окрашен в {V}.','Какого цвета {E}?'),
 'deadline':('Срок сдачи {E} — {V}.','Когда сдавать {E}?'),
 'temperature':('Температура объекта {E} составляет {V}.','Какова температура {E}?'),
 'firmware':('На {E} установлена прошивка {V}.','Какая прошивка у {E}?'),
 'frequency':('{E} передаёт сигнал на частоте {V}.','На какой частоте передаёт {E}?'),
 'manager':('Руководитель объекта {E} — {V}.','Кто руководит {E}?'),
 'destination':('{E} направляется в {V}.','Куда направляется {E}?'),
 'serial number':('Серийный номер {E} — {V}.','Какой серийный номер у {E}?'),
 'sample rate':('Частота дискретизации {E} равна {V}.','С какой частотой дискретизации работает {E}?'),
 'opening time':('{E} открывается в {V}.','Во сколько открывается {E}?'),
 'location':('{E} находится в {V}.','Где находится {E}?'),
 'weight':('{E} весит {V}.','Сколько весит {E}?'),
 'power':('Мощность объекта {E} составляет {V}.','Какова мощность {E}?'),
 'version':('Версия объекта {E} — {V}.','Какая версия у {E}?'),
 'price':('Стоимость {E} составляет {V}.','Сколько стоит {E}?'),
 'material':('{E} сделан из {V}.','Из какого материала сделан {E}?'),
 'director':('Директор объекта {E} — {V}.','Кто директор {E}?'),
 'country':('{E} расположен в стране {V}.','В какой стране {E}?'),
 'address':('Адрес объекта {E} — {V}.','Какой адрес у {E}?'),
 'production date':('{E} изготовлен {V}.','Когда изготовлен {E}?'),
}
GENERIC_EN=[('The {R} for {E} equals {V}.','Tell me the {R} for {E}.'),('For {E}, its {R} is {V}.','For {E}, what is its {R}?'),('Record the {R} of {E} as {V}.','Give me the {R} of {E}.'),('{E} has {R}: {V}.','What {R} does {E} have?')]
GENERIC_RU=[('Для {E} параметр {R} равен {V}.','Для {E} назови {R}.'),('Запиши {R} у {E} как {V}.','Какой {R} у {E}?'),('У объекта {E} {R} составляет {V}.','Покажи {R} объекта {E}.'),('{E}: {R} — {V}.','Назови {R} для {E}.')]
HELD_EN=[('According to the record, {E} has {R} equal to {V}.','Could you retrieve the {R} recorded for {E}?'),('Its {R}, in the case of {E}, is {V}.','I need to know the {R} belonging to {E}.')]
HELD_RU=[('Указано, что {R} объекта {E} равняется {V}.','Подскажи, чему равен {R} объекта {E}.'),('Для объекта {E} известно значение {R}: {V}.','Мне нужно узнать {R} для объекта {E}.')]
# Broader composition: same 25 relations, diverse transitions and interrogatives.
# Neither held-out syntax family is included verbatim.
MORE_EN=[
 ('The recorded {R} of {E} has changed to {V}.','Please retrieve the {R} for {E}.'),
 ('For the object {E}, its recorded {R} is {V}.','I need the recorded {R} of {E}.'),
 ('The assigned {R} for {E} is now {V}.','Can you tell me the {R} associated with {E}?'),
 ('We have updated the {R} for {E} to {V}.','Could you provide the {R} of {E}?'),
 ('{E} has a recorded {R} of {V}.','What is the recorded {R} associated with {E}?'),
 ('The latest {R} associated with {E} is {V}.','I would like to know the {R} for {E}.'),
 ('{V} is the recorded {R} for {E}.','What value was stored as the {R} for {E}?'),
 ('The {R} belonging to the object {E} was set to {V}.','Please look up the {R} belonging to {E}.'),
 ('Update the {R} for {E}: {V}.','Retrieve the {R} of the object {E}.'),
 ('As of today, {E} has {R} set to {V}.','Which value is the {R} for {E}?'),
 ('The specification for {E} lists {R} as {V}.','What does the record say about the {R} of {E}?'),
]
MORE_RU=[
 ('Для объекта {E} параметр {R} изменился на {V}.','Подскажи значение {R} для {E}.'),
 ('У {E} теперь {R} имеет значение {V}.','Хочу узнать {R} объекта {E}.'),
 ('В записи для {E} параметр {R} указан как {V}.','Можешь назвать {R} у объекта {E}?'),
 ('{E} получил новое значение {R}: {V}.','Найди записанный {R} для {E}.'),
 ('Новое значение {R} для {E} составляет {V}.','Сообщи значение {R} объекта {E}.'),
 ('Установленное значение {R} объекта {E} равно {V}.','Скажи, какой {R} у {E}.'),
 ('Значение {V} назначено как {R} для {E}.','Какое значение записано для {R} объекта {E}?'),
 ('Для {E} установили параметр {R} — {V}.','Пожалуйста, найди {R} для объекта {E}.'),
 ('{E} теперь имеет {R} {V}.','Мне интересен {R} объекта {E}.'),
 ('В спецификации {E} указан {R}: {V}.','Что записано про {R} у {E}?'),
]
ALT_EN={
 'access code':('The access code assigned to {E} is {V}.','Which code grants access to {E}?'),
 'office':('The working office of {E} is {V}.','Where does {E} have an office?'),
 'status':('The operating mode of {E} changed to {V}.','In which operating mode is {E}?'),
 'capacity':('The maximum load of {E} is {V}.','How many units fit inside {E}?'),
 'owner':('Ownership of {E} is held by {V}.','Who holds ownership of {E}?'),
 'color':('The surface of {E} has a {V} finish.','What is the colour of {E}?'),
 'deadline':('Completion of {E} is scheduled for {V}.','By when is {E} scheduled for completion?'),
 'temperature':('The operating temperature for {E} is {V}.','How hot does {E} operate?'),
 'firmware':('The firmware version installed in {E} is {V}.','Which firmware is used in {E}?'),
 'frequency':('The transmitting frequency of {E} is {V}.','At which frequency does {E} operate?'),
 'manager':('Management of {E} is assigned to {V}.','Who is responsible for managing {E}?'),
 'destination':('The next stop for {E} is {V}.','What is the next stop of {E}?'),
 'serial number':('The identification serial of {E} is {V}.','What identification serial does {E} carry?'),
 'sample rate':('The configured sampling frequency of {E} is {V}.','What is the configured sampling frequency for {E}?'),
 'opening time':('Opening of {E} is scheduled for {V}.','At which time is {E} scheduled to open?'),
 'location':('The physical location of {E} is {V}.','Where can I locate {E}?'),
}
ALT_RU={
 'access code':('Для {E} назначен код доступа {V}.','Какой код открывает {E}?'),
 'office':('Рабочий офис {E} расположен по адресу {V}.','В каком офисе работает {E}?'),
 'status':('Режим работы {E} изменился на {V}.','Какой режим работы у {E}?'),
 'capacity':('Предельная загрузка {E} составляет {V}.','Сколько единиц вмещает {E}?'),
 'owner':('Собственником {E} является {V}.','Кому принадлежит объект {E}?'),
 'color':('Цвет поверхности {E} — {V}.','В какой цвет окрашен {E}?'),
 'deadline':('Завершение {E} запланировано на {V}.','На какую дату назначено завершение {E}?'),
 'temperature':('Рабочая температура {E} равна {V}.','До какой температуры нагревается {E}?'),
 'firmware':('Версия прошивки на {E} теперь {V}.','Какая версия прошивки установлена на {E}?'),
 'frequency':('Рабочая частота {E} составляет {V}.','Какая рабочая частота у {E}?'),
 'manager':('Управление {E} поручено {V}.','Кто отвечает за управление {E}?'),
 'destination':('Следующая остановка {E} — {V}.','Какая следующая остановка у {E}?'),
 'serial number':('Идентификационный номер {E} — {V}.','Какой идентификационный номер у {E}?'),
 'sample rate':('Установленная частота выборки {E} составляет {V}.','Какова частота выборки для {E}?'),
 'opening time':('Открытие {E} запланировано на {V}.','На какое время запланировано открытие {E}?'),
 'location':('Местоположение {E} — {V}.','Где можно найти {E}?'),
}
NOUN_EN=['Unit','Beacon','Archive','Sensor','Station','Workshop','Motor','Depot','Facility','Array','Node','Machine','Relay','Lab','Panel','Team','Museum','Bridge','Project','Factory']
NOUN_RU=['Модуль','Реле','Датчик','Объект','Завод','Узел','Лаборатория','Архив','Станция','Мотор','Панель','Проект','Музей','Установка','Устройство','Система']
SYL_EN=['zan','ver','tek','lun','mor','dal','fer','ket','vos','bel','nir','pol','rin','hal','vis','tar','lox','zen','kar','nim']
SYL_RU=['зан','вер','тек','лун','мор','дал','фер','кет','вос','бел','нир','пол','рин','хал','вис','тар','лок','зен','кар','ним']
VAL_EN={'status':['ready','offline','maintenance','idle','operational','paused'], 'color':['bright red','dark blue','silver grey','gold','orange','white'],'material':['steel','wood','carbon fibre','aluminium','glass'],'weight':['18 kg','230 grams','6 tons'],'power':['75 W','2.1 kW','48 watts'],'temperature':['19 degrees','66 C','28 degrees'],'frequency':['72 MHz','500 Hz','2.4 GHz'],'sample rate':['12000 Hz','48000 Hz','160 Hz'],'capacity':['710 units','22 litres','64 boxes'],'price':['150 euros','320 dollars','90 pounds'],'opening time':['08:30','eleven thirty','09:00'],'deadline':['May 14','June 20','Monday'],'production date':['January 12','June 3','2021-08-14'],'country':['Norway','Argentina','Canada','Japan'],'address':['45 Maple Road','14 Hill Street'],'location':['East Wing','Sector Five','North Building'],'office':['Room 12','East Annex'],'destination':['Green Port','West Terminal']}
VAL_RU={'status':['готов','выключен','активен','остановлен','в ожидании'],'color':['синий','светло зелёный','красный','серый'],'material':['стали','дерева','алюминия','стекла'],'weight':['18 кг','230 граммов','6 тонн'],'power':['75 Вт','2.1 кВт','48 ватт'],'temperature':['19 градусов','66 градусов','28 градусов'],'frequency':['72 МГц','500 Гц','2.4 ГГц'],'sample rate':['12000 Гц','48000 Гц','160 Гц'],'capacity':['710 единиц','22 литра','64 ящика'],'price':['150 евро','320 рублей','90 долларов'],'opening time':['08:30','девять тридцать','09:00'],'deadline':['14 мая','20 июня','понедельник'],'production date':['12 января','3 июня','2021-08-14'],'country':['Норвегия','Аргентина','Канада','Япония'],'address':['улица Лесная 45','дом 14'],'location':['Восточном корпусе','Секторе Пять','Северном здании'],'office':['кабинете 12','восточном корпусе'],'destination':['Зелёный порт','Западный терминал']}

def example(rng,partition='train'):
    ru=rng.random()<.5;rel=rng.choice(RELATIONS);op=rng.choices([0,1,2],[.24,.40,.36])[0]
    name=lambda:''.join(rng.choices(SYL_RU if ru else SYL_EN,k=3)).capitalize()
    entity=rng.choice([name(), name()+' '+name(),rng.choice(NOUN_RU if ru else NOUN_EN)+' '+name(),name()+' '+rng.choice(NOUN_RU if ru else NOUN_EN)])
    vals=VAL_RU if ru else VAL_EN
    value=rng.choice(vals.get(rel,[name()+' '+name(),str(rng.randrange(100,999))+rng.choice('АВКМ' if ru else 'ABZX'),name()]))
    aliases=[a for a in ALIASES[rel] if bool(re.search('[а-яё]',a,re.I))==ru]
    alias=rng.choice(aliases or [rel])
    # Prefer nominal labels rather than verbal query clues for generic syntax.
    if rng.random()<.65:alias=aliases[0] if aliases else rel
    if partition=='ood':pair=rng.choice(HELD_RU if ru else HELD_EN)
    elif partition=='expanded':
        u=rng.random()
        if u<.35:pair=(RU if ru else EN)[rel]
        elif u<.65:pair=(ALT_RU if ru else ALT_EN).get(rel,(RU if ru else EN)[rel])
        else:pair=rng.choice((GENERIC_RU+MORE_RU) if ru else (GENERIC_EN+MORE_EN))
    elif rng.random()<.55:pair=(RU if ru else EN)[rel]
    else:pair=rng.choice(GENERIC_RU if ru else GENERIC_EN)
    template=pair[1 if op==2 else 0]
    if op==0:
        prefix=rng.choice(['Возможно, ','Если предположить, что ','Не записывай: ','Говорят, что ','Это неправда: '] if ru else ['Maybe ','If it were true that ','Do not record: ','The report claims ','It is not true that '])
        template=prefix+template
        if rng.random()<.2:template=rng.choice(['Мы обсуждали {E} вчера.','Неизвестно, что означает {R}.','Что будет, если {E} откажет?'] if ru else ['We discussed {E} yesterday.','Nobody knows {R}.','If {E} fails, call support.'])
    else:
        if rng.random()<.13 and partition!='ood':template=('Сейчас ' if ru else 'Currently, ')+template
        if rng.random()<.08:template=template.rstrip('.?')
    data={'E':entity,'R':alias,'V':value};parts=[];spans=[];offset=0
    for s in re.split(r'(\{[ERV]\})',template):
        if s in ('{E}','{R}','{V}'):
            v=data[s[1]];parts.append(v);spans.append((offset,offset+len(v),ROLE[s[1]]));offset+=len(v)
        else:parts.append(s);offset+=len(s)
    text=''.join(parts);tags=[]
    for m in TOKEN.finditer(text):tags.append(next((k for a,b,k in spans if a<=m.start() and m.end()<=b),0))
    if op==0:tags=[0]*len(tags)
    return text,op,RELATIONS.index(rel),tags,entity,rel,value if op==1 else ''

def dataset(n,seed,partition='train'):
    rng=random.Random(seed);return [example(rng,partition) for _ in range(n)]
