// Raymarched sculptures -> raw RGBA frames.  usage: sculpt obj size frames out [sdf.raw w h]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
typedef struct{float x,y,z;}V;
static inline V v(float x,float y,float z){V r={x,y,z};return r;}
static inline V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline float len(V a){return sqrtf(dot(a,a));}
static inline V norm(V a){float l=1/(len(a)+1e-9f);return v(a.x*l,a.y*l,a.z*l);}
static inline float cl(float x,float a,float b){return x<a?a:x>b?b:x;}
static inline float mx(float a,float b){return a>b?a:b;}
static inline float mn(float a,float b){return a<b?a:b;}
static inline float smin(float a,float b,float k){float h=mx(k-fabsf(a-b),0)/k;return mn(a,b)-h*h*k*.25f;}
static inline float ssub(float a,float b,float k){return -smin(-a,b,k);}
static inline float rc(V p,V a,V b,float r1,float r2){V pa=sub(p,a),ba=sub(b,a);float h=cl(dot(pa,ba)/dot(ba,ba),0,1);
 return len(v(pa.x-ba.x*h,pa.y-ba.y*h,pa.z-ba.z*h))-(r1+(r2-r1)*h);}
static inline float ell(V p,V c,V r){p=sub(p,c);V a=v(p.x/r.x,p.y/r.y,p.z/r.z),b=v(a.x/r.x,a.y/r.y,a.z/r.z);float k0=len(a),k1=len(b);return k1<1e-5f?-mn(r.x,mn(r.y,r.z)):k0*(k0-1)/k1;}
static inline float box(V p,V c,V b,float r){p=sub(p,c);float x=fabsf(p.x)-b.x+r,y=fabsf(p.y)-b.y+r,z=fabsf(p.z)-b.z+r;
 return len(v(mx(x,0),mx(y,0),mx(z,0)))+mn(mx(x,mx(y,z)),0)-r;}
static inline float cylz(V p,V c,float R,float h){p=sub(p,c);float a=sqrtf(p.x*p.x+p.y*p.y)-R,b=fabsf(p.z)-h;return mn(mx(a,b),0)+sqrtf(mx(a,0)*mx(a,0)+mx(b,0)*mx(b,0));}
enum{SKIN,HAIR,BRONZE,LEATHER,CLAY,WOOD,FUR,EYE,HORSE,FELT,DA,DB,DR,OCHRE,CHROME,DARK,BONE};
static const float COL[][3]={{.80,.55,.40},{.23,.12,.07},{.95,.62,.25},{.36,.2,.12},{.78,.42,.24},{.55,.36,.2},{.5,.42,.34},{1,1,1},{.5,.28,.15},{.78,.72,.6},{1,.18,.25},{.15,.6,1},{.95,.95,.8},{.75,.1,.06},{.85,.88,.95},{.05,.04,.04},{.88,.8,.62}};
static int OBJ;static float T;static float*S;static int SW,SH;
#define U(d2,m2) do{float q_=(d2);if(q_<d){d=q_;*m=(m2);}}while(0)
static float head(V p,int*m){float ax=fabsf(p.x);V s=v(ax,p.y,p.z);
 float d=ell(p,v(0,.25,-.05),v(.34,.4,.4));
 d=smin(d,ell(p,v(0,.0,.1),v(.255,.36,.29)),.12);
 d=smin(d,ell(p,v(0,-.28,.2),v(.13,.1,.13)),.1);
 d=smin(d,rc(s,v(.05,.185,.375),v(.2,.2,.29),.042,.04),.07);
 d=smin(d,ell(s,v(.19,.01,.25),v(.085,.06,.08)),.09);
 d=ssub(d,ell(s,v(.125,.095,.43),v(.075,.055,.075)),.06);
 d=smin(d,rc(p,v(0,.17,.37),v(0,.0,.475),.03,.048),.045);
 d=smin(d,len(sub(s,v(.042,-.01,.42)))-.034,.03);
 d=smin(d,ell(p,v(0,-.135,.375),v(.085,.02,.035)),.02);
 d=smin(d,ell(p,v(0,-.175,.37),v(.07,.022,.035)),.02);
 d=smin(d,ell(s,v(.34,.08,-.02),v(.035,.09,.06)),.03);
 d=smin(d,rc(p,v(0,-.3,-.05),v(0,-.75,-.1),.19,.25),.1);
 *m=(p.y<.055&&p.y>-.03+.03f*sinf(p.x*40)&&p.z>.15)?OCHRE:SKIN;
 float st=.010f*sinf(70*ax+12*p.y+4*sinf(9*p.y))+.006f*sinf(140*ax+30*p.z);
 U(len(sub(s,v(.122,.098,.318)))-.062,EYE);
 // hair cap, open at the face
 float hc=ell(p,v(0,.27,-.08),v(.4,.45,.44))+.012f*sinf(60*atan2f(p.x,p.z-.05f)+6*p.y)*.7f;
 hc=mx(hc,(p.z-.2f)-(p.y-.33f)*1.1f);U(hc,HAIR);
 float lk=rc(s,v(.35,.25,-.08),v(.4,-.3,-.02),.12,.11);lk=smin(lk,rc(s,v(.4,-.3,-.02),v(.36,-.85,.16),.11,.07),.05);U((lk+st)*.7f,HAIR);
 float br=ell(p,v(0,-.36,.2),v(.19,.27,.16));br=smin(br,rc(s,v(.24,-.05,.1),v(.12,-.3,.22),.05,.1),.08);
 br=smin(br,rc(p,v(0,-.5,.2),v(0,-.78,.24),.12,.04),.08);
 br=ssub(br,ell(p,v(0,-.155,.42),v(.1,.045,.12)),.03);U((br+st*1.2f)*.7f,HAIR);
 U((rc(s,v(.01,-.085,.415),v(.15,-.2,.335),.03,.016)+st*.4f)*.8f,HAIR);
 U((rc(s,v(.05,.2,.405),v(.19,.215,.32),.022,.014)+st*.3f)*.8f,HAIR);
 for(int i=0;i<4;i++){V c=sub(s,v(.4-.008f*i,-.36-.055f*i,.0+.018f*i));float a=sqrtf(c.x*c.x+c.z*c.z)-.115f+.006f*i;U(sqrtf(a*a+c.y*c.y)-.018f,BRONZE);}
 float sh=rc(s,v(0,-.92,-.08),v(.55,-.98,-.1),.27,.25)+.02f*sinf(38*p.x+7*sinf(11*p.y))*sinf(33*p.y+5*p.z)+.008f*sinf(120*p.x+60*p.y);U(sh*.6f,FUR);
 float nk=ell(p,v(0,-.72,.02),v(.34,.05,.3));U(fabsf(nk)-.0f>.02f?nk+.02f:nk,BRONZE);
 return d;}
static V fk(V a,float l,float ang){return v(a.x+l*cosf(ang),a.y+l*sinf(ang),a.z);}
static V LG[4][5];static float bob;
static void gait(){float ph=T*6.2831853f;float off[4]={0,.7,3.3,3.9};
 for(int i=0;i<4;i++){float f=ph+off[i];float z=(i&1)?-.09:.09;
  if(i<2){V a=v(.36,-.08,z);float t=-1.5708f+.75f*sinf(f);float b=.15f+1.25f*mx(0,cosf(f));LG[i][0]=a;LG[i][1]=fk(a,.33,t);LG[i][2]=fk(LG[i][1],.26,t-b);LG[i][3]=fk(LG[i][2],.09,t-b*1.15f+.25f);LG[i][4]=fk(LG[i][3],.05,t-b+.3f);}
  else{V a=v(-.47,-.05,z);float t=-1.25f+.6f*sinf(f);float b=.75f+.6f*mx(0,cosf(f));LG[i][0]=a;LG[i][1]=fk(a,.3,t);LG[i][2]=fk(LG[i][1],.25,t-b);LG[i][3]=fk(LG[i][2],.22,t-b*.45f);LG[i][4]=fk(LG[i][3],.06,t-b*.3f+.3f);}}
 bob=.03f*sinf(ph+1);}
static float rider(V p,int*m){V o=p;p.y-=bob;
 float d=rc(p,v(-.42,.02,0),v(.28,.02,0),.19,.2);d=smin(d,ell(p,v(-.47,.02,0),v(.22,.23,.17)),.1);d=smin(d,ell(p,v(.33,.0,0),v(.19,.23,.16)),.1);
 float nb=.03f*sinf(T*6.283f);
 d=smin(d,rc(p,v(.4,.08,0),v(.72,.45+nb,0),.16,.085),.12);
 d=smin(d,rc(p,v(.73,.47+nb,0),v(.97,.27+nb,0),.085,.045),.06);d=smin(d,ell(p,v(.79,.39+nb,0),v(.09,.08,.055)),.04);
 d=smin(d,len(sub(p,v(.98,.265+nb,0)))-.05,.03);
 V s=v(p.x,p.y,fabsf(p.z));
 d=smin(d,rc(s,v(.7,.52+nb,.04),v(.7,.63+nb,.05),.027,.006),.02);
 for(int i=0;i<4;i++){float w=i<2?1:1.15f;d=smin(d,rc(p,LG[i][0],LG[i][1],.12*w,.055),.07);d=smin(d,rc(p,LG[i][1],LG[i][2],.055,.032),.03);d=smin(d,rc(p,LG[i][2],LG[i][3],.032,.034),.02);}
 *m=HORSE;
 for(int i=0;i<4;i++)U(rc(p,LG[i][3],LG[i][4],.036,.046),DARK);
 U(len(sub(s,v(.8,.44+nb,.062)))-.016,EYE);
 float st=.010f*sinf(75*p.x-50*p.y);
 float mn_=rc(p,v(.33,.25,0),v(.69,.58+nb,0),.055,.05);mn_=smin(mn_,rc(p,v(.69,.58+nb,0),v(.8,.53+nb,0),.045,.02),.03);U((mn_+st)*.7f,HAIR);
 float w1=.06f*sinf(T*6.283f),tl=rc(p,v(-.66,.12,0),v(-.9,.1+w1,0),.045,.075);tl=smin(tl,rc(p,v(-.9,.1+w1,0),v(-1.12,-.12+w1*2,0),.075,.015),.05);U((tl+st)*.7f,HAIR);
 float bl=box(p,v(-.05,.12,0),v(.24,.13,.21),.05);bl=mx(bl,-(d-.012f));bl=mx(d-.02f,box(p,v(-.05,.15,0),v(.25,.22,.3),.05));U(bl,OCHRE);
 // rider
 p.y-=bob*.6f;s.y=p.y;
 float r=rc(p,v(-.03,.3,0),v(.05,.66,0),.105,.13);r=smin(r,rc(s,v(.05,.7,.05),v(.05,.7,.15),.08,.065),.05);U(r,LEATHER);
 float h=ell(p,v(.12,.93,0),v(.08,.1,.075));h=smin(h,rc(p,v(.06,.75,0),v(.1,.86,0),.055,.05),.04);h=smin(h,rc(p,v(.19,.94,0),v(.215,.905,0),.012,.018),.02);U(h,SKIN);
 U((ell(p,v(.09,.965,0),v(.095,.095,.09))+mx(0,p.x-.14f)*1.5f+st*.5f)*.6f,HAIR);
 U((rc(p,v(.03,.95,0),v(-.18,.72+w1,0),.07,.03)+st*.6f)*.7f,HAIR);
 U((ell(p,v(.165,.85,0),v(.05,.07,.05))+st*.4f)*.7f,HAIR);
 float lg=rc(s,v(-.02,.28,.12),v(.2,.08,.21),.085,.06);lg=smin(lg,rc(s,v(.2,.08,.21),v(.08,-.22,.21),.06,.04),.03);U(lg,LEATHER);
 U(rc(s,v(.08,-.24,.21),v(.18,-.27,.22),.045,.03),DARK);
 float am=rc(p,v(.06,.71,-.15),v(.18,.5,-.2),.055,.045);am=smin(am,rc(p,v(.18,.5,-.2),v(.42,.42,-.06),.045,.03),.03);
 am=mn(am,smin(rc(p,v(.04,.72,.16),v(-.14,.78,.3),.06,.047),rc(p,v(-.14,.78,.3),v(.02,.98,.3),.045,.033),.03));U(am,SKIN);
 U(rc(p,v(-.75,.86,.3),v(.85,1.11,.3),.014,.014),WOOD);
 U(ell(v(p.x*.988f+p.y*.154f,-p.x*.154f+p.y*.988f,p.z),v(1.08,.966,.3),v(.12,.032,.014)),BRONZE);
 float cp=rc(p,v(.0,.74,0),v(-.27,.45+w1,0),.15,.1)+.015f*sinf(40*p.x+20*p.y)*sinf(38*p.y);cp=mx(cp,p.x-.03f);U(cp*.65f,FUR);
 (void)o;return d;}
static float wagon(V p,int*m){V s=v(fabsf(p.x),p.y,fabsf(p.z));float d=box(p,v(0,-.12,0),v(.72,.05,.33),.01);
 d=mn(d,box(s,v(0,.02,.33),v(.72,.12,.025),.01)+.004f*sinf(p.y*70));d=mn(d,rc(s,v(.45,-.28,0),v(.45,-.28,.5),.03,.03));
 d=mn(d,rc(p,v(.7,-.14,0),v(1.25,-.2,0),.03,.025));d=mn(d,rc(p,v(1.22,-.17,-.3),v(1.22,-.17,.3),.03,.03));*m=WOOD;
 V c=sub(s,v(.45,-.28,.45));float a=-T*6.2831853f*(p.x>0?1:1);float cx=c.x*(p.x>0?1:-1);float rx=cx*cosf(a)-c.y*sinf(a);
 float w=cylz(s,v(.45,-.28,.45),.3,.045)+(fabsf(fabsf(rx)-.1f)<.008f?.012f:0);U(w*.8f,WOOD);
 U(cylz(s,v(.45,-.28,.47),.075,.09),DARK);
 float R=sqrtf((p.y-.08f)*(p.y-.08f)+p.z*p.z);float cv=mx(fabsf(R-.42f+.012f*cosf(p.x*26))-.018f,mx(fabsf(p.x)-.68f,-(p.y-.08f)));U(cv*.8f,FELT);
 for(int i=-2;i<=2;i++){V q=sub(p,v(i*.32f,.08,0));float r2=sqrtf(q.y*q.y+q.z*q.z)-.445f;U(mx(sqrtf(r2*r2+q.x*q.x)-.018f,-q.y),i&1?OCHRE:LEATHER);}
 return d;}
static float prof(float y,const float*P,int n){float t=cl((y+.75f)/1.5f,0,.9999f)*(n-1);int i=(int)t;t-=i;float a=P[i>0?i-1:0],b=P[i],c=P[i+1],e=P[i+2<n?i+2:n-1];return b+.5f*t*(c-a+t*(2*a-5*b+4*c-e+t*(3*(b-c)+e-a)));}
static float pot(V p,int*m,int k){static const float A[]={.12,.34,.5,.55,.5,.38,.33,.36,.42},B[]={.2,.42,.53,.53,.45,.39,.40,.46,.55};
 float R=sqrtf(p.x*p.x+p.z*p.z),an=atan2f(p.x,p.z);float f=prof(p.y,k?B:A,9);float bump=0;
 if(!k){if(p.y>.08f&&p.y<.7f){float q=sinf(p.y*62);bump=q>0?q*(.012f+.007f*sinf(an*64+p.y*62)):0;}else if(p.y>-.06f&&p.y<=.08f){float z=fabsf(fmodf(an*8/3.14159f+40,1.f)-.5f)*2;bump=fabsf((p.y+.06f)/.14f-z)<.16f?.014f:0;}}
 else{float yy=(p.y+.62f)/.17f;int b=(int)floorf(yy);float fr=yy-b;if(p.y>-.62f&&p.y<.7f){if(fr<.08f||fr>.9f)bump=.013f;else if(!(b&1)){float s=sinf(an*44+((b&2)?1:-1)*fr*7);bump=s>.3f?.013f:0;}else if(b%4==1){float z=fabsf(fmodf(an*10/3.14159f+40,1.f)-.5f)*2;bump=fabsf(fr-z)<.13f?.013f:0;}}}
 float d=(fabsf(R-f+.025f)-.025f+bump)*.6f;d=mx(d,fabsf(p.y)-.75f);d=mn(d,mx(R-f+.02f,fabsf(p.y+.72f)-.03f)*.7f);*m=(bump>.006f)?(k?FELT:LEATHER):CLAY;return d;}
static float dna(V p,int*m){float w=3.6f,R=.36f;float a=p.y*w;V q=v(R*cosf(a),p.y,R*sinf(a));float d=(len(sub(p,q))-.075f)*.62f;*m=DA;
 V q2=v(-q.x,p.y,-q.z);U((len(sub(p,q2))-.075f)*.62f,DB);float st=.17f;float y=roundf(p.y/st)*st;a=y*w;V e=v(R*cosf(a),y,R*sinf(a)),g=v(-e.x,y,-e.z),o=v(0,y,0);U(rc(p,e,o,.032,.032),DR);U(rc(p,o,g,.032,.032),BRONZE);return mx(d,fabsf(p.y)-1.3f);}
static float txt(V p,int*m){float u=(p.x/2.4f+.5f)*SW,w=(.5f-p.y/2.4f)*SH;u=cl(u,0,SW-1.01f);w=cl(w,0,SH-1.01f);int i=u,j=w;float a=u-i,b=w-j;float*s=S+j*SW+i;float d=(s[0]*(1-a)+s[1]*a)*(1-b)+(s[SW]*(1-a)+s[SW+1]*a)*b;
 *m=CHROME;float e=fabsf(p.z)-.17f;float x=mx(d+.03f,0),y=mx(e+.03f,0);return (mn(mx(d+.03f,e+.03f),0)+sqrtf(x*x+y*y)-.03f)*.8f;}
static float skull(V p,int*m){V s=v(fabsf(p.x),p.y,p.z);*m=BONE;
 float d=ell(p,v(0,.3,-.12),v(.43,.42,.52));
 d=smin(d,ell(p,v(0,.0,.12),v(.25,.3,.26)),.12);
 d=smin(d,rc(s,v(.04,.175,.36),v(.24,.17,.25),.05,.045),.06);
 d=smin(d,rc(s,v(.2,-.05,.27),v(.36,-.0,-.02),.055,.03),.05);
 d=ssub(d,ell(s,v(.38,.08,.12),v(.09,.2,.16)),.08);
 d=ssub(d,ell(s,v(.142,.06,.36),v(.1,.085,.24)),.03);
 d=ssub(d,rc(s,v(.0,.02,.42),v(.035,-.09,.42),.022,.042),.02);
 d=smin(d,rc(p,v(0,.13,.36),v(0,.05,.41),.028,.02),.02);
 float a=atan2f(p.x,p.z-.1f);
 float up=ell(p,v(0,-.2,.14),v(.19,.09,.21));d=smin(d,up,.05);
 float jw=rc(s,v(0,-.47,.3),v(.18,-.43,.16),.07,.055);jw=smin(jw,rc(s,v(.18,-.43,.16),v(.29,-.1,-.08),.055,.04),.06);jw=smin(jw,ell(p,v(0,-.38,.16),v(.18,.07,.19)),.04);
 d=mn(d,jw);
 float q=fabsf(fmodf(a*7.5f+40.5f,1.f)-.5f);float R=sqrtf(p.x*p.x*1.15f+(p.z-.1f)*(p.z-.1f));
 float te=mx(mx(fabsf(R-.225f)-.028f+q*q*.09f,fabsf(p.y+.29f)-.055f),-(p.z-.12f));te=mx(te,.006f-fabsf(p.y+.292f));U(te*.6f,FELT);
 if(ell(s,v(.142,.06,.36),v(.1,.085,.25))<.014f||rc(s,v(.0,.02,.42),v(.035,-.09,.42),.022,.042)<.004f)*m=DARK;
 float cr=fabsf(p.x-.13f-.04f*sinf(16*p.y)-.02f*sinf(41*p.y));if(p.y>.25&&p.z>-.1&&cr<.008f)d+=.012f;
 return d*.85f;}
static float map(V p,int*m){switch(OBJ){case 0:return head(p,m)*1.f;case 1:return rider(p,m);case 2:return wagon(p,m);case 3:return pot(p,m,0);case 4:return pot(p,m,1);case 5:return dna(p,m);case 8:return skull(p,m);default:return txt(p,m);}}
// final distance incl. material overrides
int main(int c,char**a){OBJ=atoi(a[1]);int N=atoi(a[2]),F=atoi(a[3]);if(c>5){SW=atoi(a[6]);SH=atoi(a[7]);S=malloc(4*SW*SH);FILE*f=fopen(a[5],"rb");if(!fread(S,4,SW*SH,f))return 1;fclose(f);}
 FILE*o=fopen(a[4],"wb");unsigned char*B=malloc(N*N*4);
 float SC[]={1.15,1.28,1.3,.95,.95,1.2,1.25};
 for(int f=0;f<F;f++){T=(float)f/F;float yaw=T*6.2831853f,pit=.12f,cy0=0;
  if(OBJ==0){yaw=.75f*sinf(T*6.2831853f);pit=.02f;cy0=-.12f;}if(OBJ==1){yaw=-.32f;pit=.1f;cy0=.2f;gait();}if(OBJ==2){yaw=-.6f;pit=.22f;}if(OBJ==3||OBJ==4)pit=.28f;if(OBJ==6||OBJ==7){pit=.0f;yaw=.6f*sinf(T*6.2831853f);}if(OBJ==8){yaw=.9f*sinf(T*6.2831853f);pit=.05f;}
  float cy=cosf(yaw),sy=sinf(yaw),cp=cosf(pit),sp=sinf(pit);float sc=OBJ==8?.85f:SC[OBJ>6?6:OBJ];
  #define ROT(q) ({V _q=(q);V _r=v(_q.x,_q.y*cp+_q.z*sp,-_q.y*sp+_q.z*cp);v(_r.x*cy-_r.z*sy,_r.y+cy0,_r.x*sy+_r.z*cy);})
  #pragma omp parallel for schedule(dynamic,8)
  for(int j=0;j<N;j++)for(int i=0;i<N;i++){float R=0,G=0,Bl=0,A=0;
   for(int ss=0;ss<2;ss++){float x=((i+.25f+.5f*ss)/N*2-1)*sc,y=(1-(j+.25f+.5f*ss)/N*2)*sc;float t=0;int m=0,hit=0;V p;
    for(int k=0;k<110&&t<4.4f;k++){p=ROT(v(x,y,2.2f-t));float d=map(p,&m);if(d<.0025f){hit=1;break;}t+=d*.9f;}
    if(!hit)continue;int dm;float e=.004f;float z=2.2f-t;
    #define D(dx,dy,dz) map(ROT(v(x+dx,y+dy,z+dz)),&dm)
    V n=norm(v(D(e,0,0)-D(-e,0,0),D(0,e,0)-D(0,-e,0),D(0,0,e)-D(0,0,-e)));
    float ao=cl(.35f+D(n.x*.12f,n.y*.12f,n.z*.12f)/.12f*.75f,.15f,1);
    V l=norm(v(-.55,.7,.6));float df=mx(dot(n,l),0),l2=mx(dot(n,norm(v(.8,-.1,.35))),0);V h=norm(v(l.x,l.y,l.z+1));float shn=(m==BRONZE||m==CHROME)?1.f:(m==DA||m==DB||m==DR)?.7f:.22f;
    float sp1=powf(mx(dot(n,h),0),m==CHROME?60:28)*shn;float fr=powf(1-cl(n.z,0,1),2.5f);
    const float*C=COL[m];float k=(.16f+.95f*df+.28f*l2)*ao;float r=C[0]*k,g=C[1]*k,b=C[2]*k;
    if(m==CHROME){float q=.5f+.5f*sinf(n.y*5+n.x*3+1.f);q=q*.75f+.2f;r=q*.95f;g=q;b=q*1.08f;}
    if(OBJ==8&&m==DARK){r=g=b=.01f;}else if(m==CHROME&&fabsf(p.z)<.13f){r*=.3f;g*=.3f;b*=.38f;}else if(m==EYE){r=g=b=1.3f;}else{r+=sp1+fr*.55f;g+=sp1+fr*.6f;b+=sp1+fr*.75f;}
    R+=r;G+=g;Bl+=b;A+=1;}
   unsigned char*q=B+(j*N+i)*4;float ia=A>0?1/A:0;q[0]=255*cl(powf(cl(R*ia,0,1),.8f),0,1);q[1]=255*cl(powf(cl(G*ia,0,1),.8f),0,1);q[2]=255*cl(powf(cl(Bl*ia,0,1),.8f),0,1);q[3]=A*127.5f;}
  fwrite(B,1,N*N*4,o);}
 fclose(o);return 0;}
