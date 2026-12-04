from pathlib import Path
# Compile-time specialization, preserve original files for audit.
s=Path('native.cpp').read_text(); replacements={
'constexpr int N=256,D=24,K=8,VV=16;':'constexpr int N=512,D=48,K=16,VV=32; constexpr int SUM0=96,RULE0=144,FPN_END=192,HIP0=320,BG0=368,BGD=32,CB0=432,CBD=64,UPD=4*D;',
'N,N,N,N,16,D*VV,D,24*32,24,32*24,12*D,96*12':'N,N,N,N,BGD,D*VV,D,24*CBD,24,CBD*24,12*D,UPD*12',
'i>=72&&i<96':'i>=RULE0&&i<FPN_END','i>=48&&i<72':'i>=SUM0&&i<RULE0','j>=48&&j<72':'j>=SUM0&&j<RULE0','j>=72&&j<96':'j>=RULE0&&j<FPN_END','j>=48&&j<96':'j>=SUM0&&j<FPN_END',
'corr[32]':'corr[CBD]','up[96]':'up[UPD]','h+184,16':'h+BG0,BGD','d[160+j]':'d[HIP0+j]','h+216,pred,24,32':'h+CB0,pred,24,CBD','err,corr,32,24':'err,corr,CBD,24','j<32;j++)d[216+j]':'j<CBD;j++)d[CB0+j]',
'h[48+j]':'h[SUM0+j]','h+48':'h+SUM0','up,96,12':'up,UPD,12','d[48+j]':'d[SUM0+j]','i=48+j':'i=SUM0+j','h+72':'h+RULE0','i=72+j':'i=RULE0+j'}
for a,b in replacements.items():
 assert a in s,a
 s=s.replace(a,b)
Path('native512.cpp').write_text(s)
s=Path('native_backend.py').read_text().replace('libbpcn_native.so','libbpcn_native512.so').replace('c.n==256 and c.ranges==[(48,72,10,13),(72,96,13,24)] and c.hip==(160,184) and c.bg==(184,200) and c.cb==(216,248) and c.dk==8 and c.dv==16','c.n==512 and c.ranges==[(96,144,10,13),(144,192,13,24)] and c.hip==(320,368) and c.bg==(368,400) and c.cb==(432,496) and c.dk==16 and c.dv==32').replace('torch.zeros(24),c.prediction','torch.zeros(48),c.prediction').replace('(b,256)','(b,512)').replace('(b,8,16)','(b,16,32)').replace('b,t,256','b,t,512').replace('b,256','b,512').replace('b,8,16','b,16,32')
Path('native512_backend.py').write_text(s)
