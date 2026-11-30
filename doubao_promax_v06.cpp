// doubao_promax v2 - six-map ranked duel build
// doubao_promax | Guardian v8 ranked duel edition
/*
 * RLHF-KF: an RLHF-based bot with visible-target trajectory correction,
 * mode-specific decision parameters, and guarded dueling footwork.
 * MIT License
 * 
 * Copyright (c) 2026 Hachiwii
 * Copyright (c) 2026 meow-ai-arena contributors
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "dart.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <type_traits>
#include <utility>
#include <vector>
// Public policy: gpt-6.2-astra
namespace published_0 {











using namespace dart;
using std::array;
using std::vector;

namespace {
struct Vec {
	double x = 0, y = 0;
	Vec operator+(Vec b) const { return {x+b.x,y+b.y}; }
	Vec operator-(Vec b) const { return {x-b.x,y-b.y}; }
	Vec operator*(double k) const { return {x*k,y*k}; }
	double dot(Vec b) const { return x*b.x+y*b.y; }
	double sq() const { return dot(*this); }
	double len() const { return std::sqrt(sq()); }
	Vec unit(double length = 1) const { double l=len(); return l>0.00001 ? *this*(length/l) : Vec{}; }
	Vec left() const { return {-y,x}; }
};
Vec vec(i64 x,i64 y) { return {double(x),double(y)}; }
Vec pos(const Player& p) { return vec(p.x,p.y); }
Vec vel(const Player& p) { return vec(p.vx,p.vy); }
Vec pos(const Dart& d) { return vec(d.x,d.y); }
double sat(double a) { return std::clamp(a,0.0,1.0); }
i64 ir(double x) { return (i64)std::round(x); }
double segmentSq(Vec a,Vec b) {
	Vec d=b-a;
	double u=-a.dot(d);
	if(u<=0) return a.sq();
	double dd=d.sq();
	if(u>=dd) return b.sq();
	return (a+d*(u/dd)).sq();
}
constexpr int FUTURE=22, HORIZON=13, MODES=11, HIST=80;
constexpr double PI=3.14159265358979323846;
struct Body {
	i64 x=0,y=0,vx=0,vy=0,ax=0,ay=0;
	int st=S_FREE, timer=0;
	Body()=default;
	explicit Body(const Player& p):x(p.x),y(p.y),vx(p.vx),vy(p.vy),ax(p.ax),ay(p.ay),st((int)p.st),timer((int)p.timer){}
	Vec point() const { return vec(x,y); }
	Vec speed() const { return vec(vx,vy); }
};
struct Terrain {
	Map map;
	vector<float> room, core;
	vector<char> wallNear;
	vector<int> wallPrefix;
	bool wallsInBox(int x0,int y0,int x1,int y1) const {
		int stride=map.nx+1;
		x0=std::clamp(x0,0,map.nx); y0=std::clamp(y0,0,map.ny);
		x1=std::clamp(x1+1,0,map.nx); y1=std::clamp(y1+1,0,map.ny);
		return wallPrefix[y1*stride+x1]-wallPrefix[y1*stride+x0]
			 - wallPrefix[y0*stride+x1]+wallPrefix[y0*stride+x0] > 0;
	}
	struct Edge { int to; float meters; };
	vector<vector<Edge>> edges;
	vector<float> brush;
	vector<char> usable;
	int index(int x,int y) const { return y*map.nx+x; }
	int index(Vec p) const {
		return index(std::clamp(int(p.x/CELL),0,map.nx-1),std::clamp(int(p.y/CELL),0,map.ny-1));
	}
	double sample(const vector<float>& values,Vec p) const {
		double gx=std::clamp(p.x/CELL-0.5,0.0,double(map.nx-1));
		double gy=std::clamp(p.y/CELL-0.5,0.0,double(map.ny-1));
		int x=int(gx),y=int(gy), xx=std::min(x+1,map.nx-1), yy=std::min(y+1,map.ny-1);
		double a=gx-x,b=gy-y;
		return (1-a)*((1-b)*values[index(x,y)]+b*values[index(x,yy)])
			+ a*((1-b)*values[index(xx,y)]+b*values[index(xx,yy)]);
	}
};
struct Past {
	Player me;
	Dart dart;
	Action action;
};
struct Line {
	Vec a,b;
	bool on=false;
};
struct Threat {
	array<Line,HORIZON> s{};
	double weight=0;
	bool known=false, returning=false;
	int owner=-1;
	int signal=0;
};
struct Model {
	array<Body,FUTURE+1> b{};
	array<Body,MAX_DELAY+1> history{};
	double w=0;
};
struct Forecast {
	int time=-1000, context=0;
	Vec location;
	array<array<Vec,3>,MODES> point{};
};
struct Learning {
	array<Forecast,HIST> record{};
	double success[5][MODES]{};
	array<double,6> aimSkill{};
	int shots=0, lastShot=-1000;
	int parries=0,lastParry=-1000;
};
struct Fog {
	int entry=-10000,phase=-1;
	vector<float> reach;
	array<Vec,4> center{};
	array<double,4> weight{};
	double spread=0;
};
struct Evasion {
	array<Vec,FUTURE+1> point{};
};
struct Person {
	Player observed;
	array<Model,MODES> model;
	double confidence=1, dist=0;
	double occupied=0;
	bool enemy=false, active=false, hand=false;
	int ready=100;
	array<array<Evasion,4>,MODES> evade{};
};
struct Rush {
	Vec center,aim,heading;
	double weight;
	int owner, time;
};
struct Route {
	Vec move, aim;
	int action=A_NONE;
	double value=-1e20;
	int follow=-1;
	int parry=-1;
	int turn=-1;
	Vec after{};
};

struct Bot {
	const GameInfo* gi=nullptr;
	const Config* c=nullptr;
	const Obs* obs=nullptr;
	vector<Terrain> terrain;
	array<Vec,32> compass{};
	array<Past,HIST> history{};
	array<Player,MAXP> last{};
	array<int,MAXP> lastSeen{};
	array<Person,MAXP> people{};
	array<Learning,MAXP> learned{};
	array<Fog,MAXP> fog{};
	vector<Threat> threats;
	vector<Rush> rushes;
	int now=0, lag=0, seat=0, n=0, enemies=0, focus=-1;
	Vec here, home, previousMove;
	double nearest=30000;
	double recovery=1;
	double pressure=0;
	vector<float> strategy;
	int strategyPhase=-1, strategyTime=-100, strategyDart=-1;
	vector<i64> kickDisplacement;
	struct Landing { int x=0, y=0, vx=0, vy=0, first=-1; bool fatal=false; };
	mutable array<Landing,4096> kickCache{};
	mutable int wallSlides=0;
	double flank=0;
	int blockedRun=0;
	array<int,MAXP> contactTime{};
	array<Vec,MAXP> contactPos{};
	double dartRadius=0;

	int phase(int t) const {
		if(t<c->col_start) return 0;
		return std::min(int(terrain.size())-1,1+int((t-c->col_start)/c->col_every));
	}
	const Terrain& land(int t) const { return terrain[phase(t)]; }
	bool pit(Vec p,int t) const { return cell_of_point(*c,gi->M(),ir(p.x),ir(p.y),t)==C_PIT; }
	bool wall(Vec a,Vec b,int t) const {
		return wall_between(land(t).map,ir(a.x),ir(a.y),ir(b.x),ir(b.y));
	}
	bool pitBehind(Vec victim,Vec direction,int first) const {
		Vec v=direction.unit(c->kick_v);
		int vx=int(ir(v.x)),vy=int(ir(v.y)),x=int(ir(victim.x)),y=int(ir(victim.y));
		int last=first+int(c->kick_stun)-1;
		i64 ex=x+(vx<0?-1:1)*kickDisplacement[std::abs(vx)];
		i64 ey=y+(vy<0?-1:1)*kickDisplacement[std::abs(vy)];
		i64 pad=c->body_r+2;
		const Terrain& z=land(first);
		if(!z.wallsInBox(cell_index(std::min<i64>(x,ex)-pad),cell_index(std::min<i64>(y,ey)-pad),
						 cell_index(std::max<i64>(x,ex)+pad),cell_index(std::max<i64>(y,ey)+pad)))
			return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT;
		// Adjacent hypotheses share a landing estimate. Keep exact phase transitions distinct.
		int tx=int(rdiv(x,40)),ty=int(rdiv(y,40)),ux=int(rdiv(vx,8)),uy=int(rdiv(vy,8));
		int terrainKey=phase(first)==phase(last)?phase(first):-1-first;
		unsigned key=unsigned(tx)*23981u+unsigned(ty)*17077u+unsigned(ux)*1031u+unsigned(uy)*733u+unsigned(terrainKey);
		Landing& cached=kickCache[(key^(key>>13))%kickCache.size()];
		if(cached.first==terrainKey && cached.x==tx && cached.y==ty && cached.vx==ux && cached.vy==uy) return cached.fatal;
		if(wallSlides>=70) return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT && !wall(victim,vec(ex,ey),first);
		++wallSlides;
		Body b; b.x=x; b.y=y; b.vx=vx; b.vy=vy; b.st=S_STUN; b.timer=int(c->kick_stun);
		for(int t=first;t<=last;++t) advance(b,{},t);
		cached={tx,ty,ux,uy,terrainKey,pit(b.point(),last)};
		return cached.fatal;
	}
	bool kickProtected(const Body& b) const {
		return b.st==S_STUN || (b.st==S_FREE && b.timer>0);
	}
	void init(const GameInfo& game) {
		gi=&game; c=&gi->cfg; seat=gi->seat; n=gi->n;
		dartRadius=c->body_r+c->dart_r;
		kickDisplacement.resize(c->kick_v+1);
		for(int initial=0;initial<=c->kick_v;++initial) {
			i64 speed=initial, distance=0;
			for(int j=0;j<c->kick_stun && speed;++j) {
				distance+=speed;
				speed=rdiv(speed*c->kick_keep,1000);
			}
			kickDisplacement[initial]=distance;
		}
		for(int i=0;i<32;++i) compass[i]={std::cos(2*PI*i/32),std::sin(2*PI*i/32)};
		const Map& base=gi->M();
		terrain.resize(base.nwave+1);
		Vec sum{}; double total=0;
		for(int y=0;y<base.ny;++y) for(int x=0;x<base.nx;++x) {
			if(base.wave(x,y)<0 && (base.at(x,y)==C_GRASS || base.at(x,y)==C_FLOOR)) {
				sum=sum+vec(cell_center(x),cell_center(y)); total++;
			}
		}
		home=total?sum*(1/total):vec(base.width()/2,base.height()/2);
		for(int f=0;f<=base.nwave;++f) makeTerrain(f);
		lastSeen.fill(-1000); contactTime.fill(-1000);
		for(int k=0;k<n;++k) {
			last[k].x=gi->spx[k]; last[k].y=gi->spy[k]; lastSeen[k]=0;
		}
		threats.reserve(140);
	}
	void makeTerrain(int f) {
		Terrain& z=terrain[f];
		const Map& base=gi->M();
		int t=f?int(c->col_start+(f-1)*c->col_every):0;
		z.map=live_map(*c,base,t);
		int nx=base.nx,ny=base.ny,N=nx*ny;
		z.room.resize(N); z.core.assign(N,1e5f); z.wallNear.resize(N);
		z.wallPrefix.assign((nx+1)*(ny+1),0);
		for(int y=0;y<ny;++y) {
			int row=0;
			for(int x=0;x<nx;++x) {
				row+=z.map.at(x,y)==C_WALL;
				z.wallPrefix[(y+1)*(nx+1)+x+1]=z.wallPrefix[y*(nx+1)+x+1]+row;
			}
		}
		vector<char> okay(N);
		using Node=std::pair<float,int>;
		std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
		for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
			int j=y*nx+x;
			Vec p=vec(cell_center(x),cell_center(y));
			int near=0;
			double minSq=3500*3500;
			for(int dy=-5;dy<=5;++dy) for(int dx=-5;dx<=5;++dx) {
				int cell=z.map.at(x+dx,y+dy);
				if(cell==C_WALL && std::abs(dx)<=2 && std::abs(dy)<=2) near=1;
				if(cell!=C_PIT && cell!=C_WALL) continue;
				double a=std::max(0.0,std::abs(dx)*double(CELL)-CELL*0.5);
				double b=std::max(0.0,std::abs(dy)*double(CELL)-CELL*0.5);
				minSq=std::min(minSq,a*a+b*b);
			}
			z.wallNear[j]=char(near); z.room[j]=float(std::sqrt(minSq));
			int cell=z.map.at(x,y);
			okay[j]=(cell==C_GRASS || cell==C_FLOOR);
			if(!okay[j]) continue;
			if(base.wave(x,y)<0) {
				float priority=float(0.13*(p-home).len() + 0.33*std::max(0.0,1300-z.room[j]*1.0));
				z.core[j]=priority; pq.push({priority,j});
			}
		}
		while(!pq.empty()) {
			auto [value,j]=pq.top(); pq.pop();
			if(value!=z.core[j]) continue;
			int x=j%nx,y=j/nx;
			for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
				if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
				int k=(y+dy)*nx+x+dx;
				if(!okay[k]) continue;
				float cost=dx&&dy?707.f:float(CELL);
				if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=500;
				float nv=value+cost+(z.room[k]<300?85:0);
				if(nv<z.core[k]) { z.core[k]=nv; pq.push({nv,k}); }
			}
		}
		for(int j=0;j<N;++j) {
			if(z.core[j]>50000) {
				Vec p=vec(cell_center(j%nx),cell_center(j/nx));
				z.core[j]=float((p-home).len()+650);
			}
		}
		z.edges.resize(N); z.brush.resize(N); z.usable=okay;
		for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
			int j=y*nx+x;
			if(!okay[j]) continue;
			Vec from=vec(cell_center(x),cell_center(y));
			if(z.map.at(x,y)==C_GRASS) {
				int count=0;
				for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) count+=z.map.at(x+dx,y+dy)==C_GRASS;
				z.brush[j]=0.7f+0.3f*count/25.f;
			}
			for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
				if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
				int q=(y+dy)*nx+x+dx;
				if(!okay[q]) continue;
				float cost=(dx&&dy?1.4142f:1.f)*CELL/1000.f;
				if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=0.28f;
				if(z.wallNear[q] && circle_hits_wall(z.map,c->body_r,cell_center(x+dx),cell_center(y+dy))) cost+=0.52f;
				z.edges[j].push_back({q,cost});
			}
			double jump=c->dash_t*c->dash_v;
			for(int u=0;u<32;u+=2) {
				Vec end=from+compass[u]*jump;
				int xx=cell_index(ir(end.x)),yy=cell_index(ir(end.y));
				if(!base.inside(xx,yy) || !okay[yy*nx+xx]) continue;
				bool crosses=false,clear=true;
				for(int p=1;p<=6;++p) {
					Vec v=from+compass[u]*(jump*p/6);
					int tx=cell_index(ir(v.x)), ty=cell_index(ir(v.y));
					crosses|=z.map.at(tx,ty)==C_PIT;
					if(circle_hits_wall(z.map,c->body_r,ir(v.x),ir(v.y))) { clear=false; break; }
				}
				if(clear && crosses) z.edges[j].push_back({yy*nx+xx,2.45f});
			}
		}
	}

	void updateStrategy() {
		int f=phase(now), ds=int(obs->my_dart().st);
		if(focus>=0 && wall(here,prediction(focus,0).point(),now)) blockedRun=std::min(100,blockedRun+1);
		else blockedRun=std::max(0,blockedRun-6);
		flank=sat((blockedRun-24)/40.);
		if(strategyPhase==f && strategyDart==ds && now-strategyTime<7) return;
		strategyPhase=f; strategyDart=ds; strategyTime=now;
		const Terrain& z=terrain[f];
		int nx=z.map.nx,ny=z.map.ny,N=nx*ny;
		strategy.assign(N,-100);
		using Node=std::pair<float,int>;
		std::priority_queue<Node> pq;
		bool hand=ds==D_HAND;
		double late=sat((now-c->col_start+70)/110.);
		for(int i=0;i<N;++i) {
			if(!z.usable[i]) continue;
			int x=i%nx,y=i/nx; Vec p=vec(cell_center(x),cell_center(y));
			double q=-(0.25+0.64*late)*z.core[i]/1000+0.53*std::min(2.,z.room[i]/1000.);
			i64 fall=cell_fall_step(*gi,x,y);
			if(fall>=0) q-=12*sat((now+48+std::min(22.,(p-here).len()/c->run_v)-fall)/42.);
			double closest=100,second=100;
			for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
				double d=(p-prediction(k,2).point()).len()/1000.;
				if(d<closest) { second=closest; closest=d; } else second=std::min(second,d);
				if(people[k].ready<7) q-=(hand?0.75:1.35)*std::max(0.,3.9-d);
			}
			if(closest<90) {
				q-=(hand?0.46:0.17)*std::max(0.,closest-5.1);
				if(closest>c->see_r/1000.+0.15) q+=z.brush[i]*(hand?5.2:2.4);
			}
			if(focus>=0 && closest<9.1 && flank>0.10) {
				bool blocked=wall(p,prediction(focus,2).point(),now);
				if(hand && !blocked) q+=4.9*flank*sat((8.4-closest)/3.0);
				if(!hand && blocked && people[focus].ready<6) q+=2.7*flank*sat((8.6-closest)/3.0);
			}
			q-=0.86*std::max(0.,5.4-second);
			if(ds==D_GROUND || ds==D_RISE) q-=recovery*0.63*std::min(6.,(pos(obs->my_dart())-p).len()/1000.);
			strategy[i]=float(q); pq.push({float(q),i});
		}
		while(!pq.empty()) {
			auto [value,i]=pq.top(); pq.pop();
			if(value!=strategy[i]) continue;
			for(auto e:z.edges[i]) {
				float candidate=value-e.meters*0.54f;
				if(candidate>strategy[e.to]) { strategy[e.to]=candidate; pq.push({candidate,e.to}); }
			}
		}
		for(int i=0;i<N;++i) if(!z.usable[i]) {
			float v=-99;
			for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
				int x=i%nx+dx,y=i/nx+dy;
				if(z.map.inside(x,y) && z.usable[y*nx+x]) v=std::max(v,strategy[y*nx+x]);
			}
			strategy[i]=v-0.6f;
		}
	}
	void begin(Body& b,int act,Vec aim,bool hand) const {
		bool cancel=b.st==S_DASH && c->dash_slash && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t && act==A_MELEE;
		if(b.st!=S_FREE && !cancel && b.st!=S_RECALL) return;
		if(act==A_NONE) return;
		Vec dir=aim.unit(1000);
		b.ax=ir(dir.x); b.ay=ir(dir.y);
		if(act==A_DASH) { b.st=S_DASH; b.timer=int(c->dash_pre+c->dash_t+c->dash_post); }
		else if(act==A_THROW) { b.st=S_THROW; b.timer=int(c->throw_pre); }
		else if(act==A_MELEE) { b.st=hand?S_SLASH:S_KICK; b.timer=int(hand?c->slash_pre:c->kick_pre); }
		else if(act==A_RECALL && b.st!=S_RECALL) { b.st=S_RECALL; b.timer=int(c->recall_pre); }
	}
	// Simulate a single body with the same speed cap and wall slide as the referee.
	bool advance(Body& b,Vec move,int t) const {
		const Terrain& z=land(t);
		bool dash=b.st==S_DASH && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t;
		bool airborne=(dash && b.timer>c->dash_post+1) || (b.st==S_STUN && b.timer>1);
		i64 vx,vy;
		if(dash) {
			vx=rdiv(b.ax*c->dash_v,1000); vy=rdiv(b.ay*c->dash_v,1000);
		} else if(b.st==S_STUN) {
			vx=b.vx; vy=b.vy;
		} else {
			double speed=b.st==S_FREE?c->run_v:(b.st==S_THROW || b.st==S_THROWN)?c->run_v*c->throw_move/100.:0;
			Vec target=move*speed;
			vx=ir(target.x); vy=ir(target.y);
			i64 dx=vx-b.vx,dy=vy-b.vy;
			i64 q=dx*dx+dy*dy;
			if(q>=(c->acc+1)*(c->acc+1)) {
				i64 l=(i64)std::sqrt(double(q));
				vx=b.vx+rdiv(dx*c->acc,l); vy=b.vy+rdiv(dy*c->acc,l);
			}
		}
		if(z.wallNear[z.index(b.point())] || z.wallNear[z.index(vec(b.x+vx,b.y+vy))])
			move_body(z.map,c->body_r,b.x,b.y,vx,vy);
		else { b.x+=vx; b.y+=vy; }
		b.vx=vx; b.vy=vy;
		if(dash && b.timer==c->dash_post+1) {
			b.vx=rdiv(vx*c->run_v,c->dash_v); b.vy=rdiv(vy*c->run_v,c->dash_v);
		} else if(b.st==S_STUN) {
			b.vx=rdiv(vx*c->kick_keep,1000); b.vy=rdiv(vy*c->kick_keep,1000);
		}
		if(b.st!=S_FREE && b.st!=S_DEAD && --b.timer<=0) {
			if(b.st==S_THROW) { b.st=S_THROWN; b.timer=int(c->throw_post); }
			else if(b.st==S_SLASH) { b.st=S_SLASHED; b.timer=int(c->slash_post); }
			else if(b.st==S_KICK) { b.st=S_KICKED; b.timer=int(c->kick_post); }
			else { b.timer=b.st==S_STUN?1:0; b.st=S_FREE; }
		} else if(b.st==S_FREE && b.timer>0) --b.timer;
		return airborne || !pit(b.point(),t);
	}
	void predictStep(Body& b,Vec intent,int t) const {
		Body old=b;
		if(advance(b,intent,t)) return;
		// At a pit rim most opponents turn or stop. Preserve lock timers.
		if(old.st==S_FREE || old.st==S_THROW || old.st==S_THROWN) {
			Body bx=old,by=old;
			bool x=advance(bx,{intent.x,0},t), y=advance(by,{0,intent.y},t);
			if(x && (!y || (bx.point()-old.point()).sq()>(by.point()-old.point()).sq())) b=bx;
			else if(y) b=by;
			else { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
		} else { b.x=old.x; b.y=old.y; }
	}
	Vec selfAt(int t) const { return t>=now?here:pos(history[std::max(0,t)%HIST].me); }
	Player hiddenPlayer(int k,int t) {
		Player p=last[k];
		Vec old=pos(p),myPast=selfAt(t);
		int age=std::max(0,t-lastSeen[k]);
		Vec estimate=old+vel(p)*std::min(4,age);
		const Terrain& z=land(t); const Map& m=z.map; int N=m.nx*m.ny;
		Fog& f=fog[k];
		if(f.entry!=lastSeen[k] || f.phase!=phase(t)) {
			f.entry=lastSeen[k]; f.phase=phase(t); f.reach.assign(N,1e7f);
			using Node=std::pair<float,int>;
			std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
			double closest=1e20;
			for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
				Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx));
				closest=std::min(closest,(pt-old).len());
			}
			for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
				Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx)); double dist=(pt-old).len();
				if(dist<=std::max(closest+180.,double(c->run_v)+CELL*0.72)) {
					f.reach[i]=float(dist); pq.push({float(dist),i});
				}
			}
			while(!pq.empty()) {
				auto [d,i]=pq.top(); pq.pop();
				if(d!=f.reach[i]) continue;
				for(auto edge:z.edges[i]) if(m.c[edge.to]==C_GRASS && edge.meters<1.35) {
					float nd=d+edge.meters*1000;
					if(nd<f.reach[edge.to]) { f.reach[edge.to]=nd; pq.push({nd,edge.to}); }
				}
			}
		}
		vector<std::pair<Vec,double>> locations;
		double minD=1e30,bestWeight=-1,reach=age*c->run_v+CELL*0.82;
		Vec likely=estimate,danger=estimate;
		for(int i=0;i<N;++i) {
			if(m.c[i]!=C_GRASS || f.reach[i]>reach) continue;
			Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
			double dist=(q-myPast).len();
			if(dist<c->see_r-CELL*0.59) continue;
			double stay=(q-estimate).len(), sigma=410+std::min(35,age)*47.;
			double w=0.20+0.78*std::exp(-stay/sigma)+0.85*std::exp(-std::abs(dist-4200)/2500)
				+0.48*std::exp(-z.core[i]/3300.);
			w*=0.12+0.88*sat((dist-c->see_r+CELL*0.65)/CELL);
			if(w>bestWeight) { bestWeight=w; likely=q; }
			if(dist<minD) { minD=dist; danger=q; }
			locations.push_back({q,w});
		}
		if(locations.empty()) {
			double err=1e30; Vec best=estimate;
			for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
				Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
				double v=(q-estimate).len()+5*std::max(0.,c->see_r-(q-myPast).len());
				if(v<err) {err=v; best=q;}
			}
			locations.push_back({best,1}); likely=danger=best;
		}
		f.center[0]=likely; f.center[1]=danger;
		for(int j=2;j<4;++j) {
			double best=-1;
			for(auto [q,w]:locations) {
				double d=1e30;
				for(int u=0;u<j;++u) d=std::min(d,(q-f.center[u]).sq());
				if(d*w>best) {best=d*w; f.center[j]=q;}
			}
		}
		for(int iter=0;iter<3;++iter) {
			array<Vec,4> sums{}; f.weight.fill(0);
			for(auto [q,w]:locations) {
				int idx=0;
				for(int j=1;j<4;++j) if((q-f.center[j]).sq()<(q-f.center[idx]).sq()) idx=j;
				sums[idx]=sums[idx]+q*w; f.weight[idx]+=w;
			}
			for(int i=0;i<4;++i) if(f.weight[i]) {
				Vec mean=sums[i]*(1/f.weight[i]); double best=1e30;
				for(auto [q,w]:locations) if((q-mean).sq()<best) {best=(q-mean).sq(); f.center[i]=q;}
			}
		}
		double total=0; for(double w:f.weight) total+=w;
		for(double& w:f.weight) w/=total;
		int central=0;
		for(int j=1;j<4;++j) if(f.weight[j]>f.weight[central]) central=j;
		std::swap(f.center[0],f.center[central]); std::swap(f.weight[0],f.weight[central]);
		f.spread=0;
		for(auto [q,w]:locations) f.spread+=(q-f.center[0]).len()*w/total;
		Vec h=f.center[0];
		p.x=ir(h.x); p.y=ir(h.y); p.vx=p.vy=0; p.st=S_FREE; p.timer=0; p.expose=0; p.cd=0;
		return p;
	}
	Vec priorAim(int policy,int seen,double travel) const {
		Vec base=selfAt(seen);
		const Player& self=history[seen%HIST].me;
		double lead=policy==0?0:policy==1?double(c->delay):policy==2?double(c->delay+c->throw_pre)+0.5*travel:
			double(c->delay+c->throw_pre)+travel;
		Vec v=vel(self);
		if(policy==4 && seen>=3) v=(base-selfAt(seen-3))*(1./3);
		if(v.len()>c->run_v) v=v.unit(c->run_v);
		if(self.st==S_DASH || self.st==S_STUN) {
			Body b(self);
			for(int j=0;j<int(lead+0.5) && b.st!=S_FREE;++j) predictStep(b,{},seen+j);
			return b.point();
		}
		return base+v*lead;
	}
	Vec modeledAim(Vec origin,int seen,double travel) const {
		const Past& own=history[seen%HIST];
		Vec start=pos(own.me),toward=(origin-start).unit();
		Vec drift=vel(own.me)*(1./c->run_v);
		if(drift.sq()>1) drift=drift.unit();
		Vec smooth=seen>=4?(start-selfAt(seen-4))*(1./(4*c->run_v)):drift;
		if(smooth.sq()>1) smooth=smooth.unit();
		Vec goal=own.dart.st==D_GROUND?(pos(own.dart)-start).unit():(home-start).unit();
		const array<Vec,7> motion={drift,Vec{},smooth,goal,toward,toward.left(),toward.left()*(-1)};
		const array<double,7> weight={0.22,0.18,0.19,0.13,0.12,0.08,0.08};
		array<Vec,7> positions{};
		Vec mean{};
		int len=std::clamp(int(std::round(c->delay+c->throw_pre+travel)),3,20);
		for(int m=0;m<7;++m) {
			Body b(own.me);
			for(int j=0;j<len;++j) {
				if(b.st==S_FREE && !motion[m].sq() && !b.vx && !b.vy) break;
				predictStep(b,motion[m],seen+j);
			}
			positions[m]=b.point(); mean=mean+b.point()*weight[m];
		}
		double best=-1; Vec result=mean;
		for(int m=-1;m<7;++m) {
			Vec target=m<0?mean:positions[m]; Vec axis=(target-origin).unit();
			double score=0;
			for(int i=0;i<7;++i) {
				double error=std::abs((positions[i]-origin).dot(axis.left()));
				score+=weight[i]*sat((dartRadius+325-error)/(dartRadius+180));
			}
			if(score>best) { best=score; result=target; }
		}
		return result;
	}
	void learnAim(int k,int r,const Player& p) {
		int when=r-int(c->throw_pre-p.timer);
		Learning& l=learned[k];
		if(p.st!=S_THROW || when<0 || l.lastShot==when) return;
		l.lastShot=when;
		int seen=std::max(0,when-int(c->delay));
		Vec origin=pos(p),dir=vec(p.ax,p.ay).unit(), personal=selfAt(seen);
		if((personal-origin).dot(dir)<0 || (personal-origin).len()>c->range+2200) return;
		double travel=(personal-origin).len()/(0.81*c->dart_v);
		array<double,6> errors{};
		for(int j=0;j<5;++j) errors[j]=std::abs((priorAim(j,seen,travel)-origin).dot(dir.left()));
		errors[5]=std::abs((modeledAim(origin,seen,travel)-origin).dot(dir.left()));
		if(*std::min_element(errors.begin(),errors.end())>1450) return;
		++l.shots;
		for(int j=0;j<6;++j) {
			double likelihood=std::exp(-errors[j]/600);
			l.aimSkill[j]=0.65*l.aimSkill[j]+0.35*likelihood;
		}
	}
	void trackPeople() {
		const int r=now-lag;
		enemies=0; nearest=1e9; focus=-1;
		double minCost=1e30;
		for(int k=0;k<n;++k) {
			Person& e=people[k];
			e.active=k!=seat && obs->p[k].alive;
			e.enemy=!is_mate(*gi,k) && k!=seat;
			if(!e.active) continue;
			if(obs->p[k].vis) { e.observed=obs->p[k]; last[k]=e.observed; lastSeen[k]=r; }
			else e.observed=hiddenPlayer(k,r);
			e.confidence=obs->p[k].vis?1:0.93/(1+fog[k].spread/3600);
			e.hand=obs->d[k].st==D_HAND && e.observed.st!=S_THROW;
			e.ready=e.hand ? -lag : 100;
			if(obs->d[k].st==D_GROUND) {
				double need=(pos(e.observed)-pos(obs->d[k])).len()-c->pick_r;
				e.ready=int(std::ceil(std::max(0.,need)/c->run_v))-lag;
				if(need>3600) e.ready=100;
			}
			Player& p=e.observed;
			Learning& learning=learned[k];
			if(obs->p[k].vis) learnAim(k,r,p);
			if(obs->p[k].vis && (p.st==S_SLASH || p.st==S_SLASHED) && r-learning.lastParry>c->slash_post+c->slash_pre) {
				const Dart& ours=history[r%HIST].dart;
				if(dart_flying(ours.st) && (pos(ours)-pos(p)).len()<c->slash_reach+2*c->dart_v) {
					++learning.parries; learning.lastParry=r;
				}
			}
			Vec target=here;
			for(int j=0;j<n;++j) if(j!=seat && j!=k && gi->team[j]!=gi->team[k] && obs->p[j].alive && obs->p[j].vis &&
				(pos(obs->p[j])-pos(p)).sq()<(target-pos(p)).sq()) target=pos(obs->p[j]);
			Vec v=vel(p);
			Vec carry=v*(1.0/c->run_v);
			if(carry.sq()>1) carry=carry.unit();
			if((p.st==S_THROW || p.st==S_THROWN) && v.sq()>100) carry=v.unit();
			if(p.st==S_DASH) carry=vec(p.ax,p.ay).unit();
			Vec chase=(target-pos(p)).unit(), side=chase.left();
			Vec item=chase;
			if(obs->d[k].st==D_GROUND) item=(pos(obs->d[k])-pos(p)).unit();
			bool still=v.sq()<1600;
			Vec smooth=carry;
			if(r>=4 && learning.record[(r-4)%HIST].time==r-4) {
				smooth=(pos(p)-learning.record[(r-4)%HIST].location)*(1./(4*c->run_v));
				if(smooth.sq()>1) smooth=smooth.unit();
			}
			Vec radial=(home-pos(p)).unit();
			array<Vec,MODES> dir={carry,Vec{},chase,side,side*(-1),chase*(-1),item,(carry+chase*0.6).unit(),smooth,radial,chase};
			array<double,MODES> w={0.24,0.12,0.10,0.055,0.055,0.045,0.045,0.07,0.16,0.07,0.04};
			if(still) { w[0]=0.15; w[1]=0.24; }
			if(obs->d[k].st==D_GROUND) { w[6]+=0.24; w[0]*=0.75; w[2]*=0.5; }
			const int times[3]={4,8,13};
			int context=p.st==S_DASH || p.st==S_STUN ? 4:e.hand ? ((here-pos(p)).len()>7700?0:1):obs->d[k].st==D_GROUND?3:2;
			Forecast& forecast=learning.record[r%HIST];
			if(obs->p[k].vis && forecast.time!=r) {
				for(int u=0;u<3;++u) {
					if(r<times[u]) continue;
					const Forecast& old=learning.record[(r-times[u])%HIST];
					if(old.time!=r-times[u]) continue;
					for(int m=0;m<MODES;++m) {
						double score=std::exp(-(old.point[m][u]-pos(p)).len()/(380+times[u]*46));
						double& q=learning.success[old.context][m];
						q+=0.04*(score-q);
					}
				}
				forecast.time=r; forecast.context=context; forecast.location=pos(p);
			}
			for(int m=0;m<MODES;++m) w[m]*=std::exp(4.8*learning.success[context][m]);
			if(!obs->p[k].vis) {
				array<double,4> group{};
				for(int m=0;m<MODES;++m) group[m%4]+=w[m];
				for(int m=0;m<MODES;++m) w[m]*=fog[k].weight[m%4]/group[m%4];
			}
			double sum=0; for(double a:w) sum+=a;
			for(int m=0;m<MODES;++m) {
				Model& model=e.model[m]; model.w=w[m]/sum;
				Body b(p);
				if(!obs->p[k].vis) { Vec q=fog[k].center[m%4]; b.x=ir(q.x); b.y=ir(q.y); }
				model.history[0]=b;
				for(int j=0;j<lag+FUTURE;++j) {
					if(j==lag) model.b[0]=b;
					Vec intent=dir[m];
					if(m!=0 && m!=1 && j<2 && !still) intent=carry;
					if(m==6 && obs->d[k].st==D_GROUND) intent=(pos(obs->d[k])-b.point()).unit();
					if(m==10 && !j && p.st==S_FREE && !p.cd && (target-pos(p)).len()<6300)
						begin(b,A_DASH,(e.hand?chase:item),e.hand);
					if((m==10 || m==2) && p.st==S_DASH && b.st==S_DASH && b.timer<=c->dash_post+c->dash_t-1 &&
						b.timer>c->dash_post && (b.point()+b.speed()-target).len()<c->slash_reach) begin(b,A_MELEE,chase,e.hand);
					predictStep(b,intent,r+j);
					if(obs->p[k].vis) for(int u=0;u<3;++u) if(j+1==times[u]) forecast.point[m][u]=b.point();
					if(j<lag) model.history[j+1]=b;
					if(j>=lag) model.b[j-lag+1]=b;
				}
			}
			e.dist=(e.model[0].b[0].point()-here).len();
			e.occupied=(target-here).sq()>500*500 ? sat((e.dist-(pos(p)-target).len()+350)/3500.) : 0;
			if(e.enemy) {
				enemies++;
				nearest=std::min(nearest,e.dist);
				double cost=e.dist+1000*(1-e.confidence)+(wall(here,e.model[0].b[0].point(),now)?1300:0);
				if(cost<minCost) { minCost=cost; focus=k; }
			}
		}
	}
	const Body& prediction(int k,int dt,int m=0) const {
		return dt<0 ? people[k].model[m].history[std::max(0,lag+dt)] : people[k].model[m].b[std::min(FUTURE,dt)];
	}
	// Own movement is current. A body push can locate a nearby opponent before vision catches up.
	void contactObservation() {
		if(now<=0) return;
		const Past& prev=history[(now-1)%HIST];
		const Action& a=prev.action;
		Body solo(prev.me);
		if(solo.st==S_RECALL && (a.mx || a.my || (a.act!=A_RECALL && a.act!=A_NONE))) {solo.st=S_FREE; solo.timer=0;}
		if(a.act) begin(solo,int(a.act),vec(a.ax,a.ay),prev.dart.st==D_HAND);
		Vec motion=vec(a.mx,a.my)*0.001;
		if(motion.sq()>1) motion=motion.unit();
		advance(solo,motion,now-1);
		Vec push=here-solo.point();
		double len=push.len();
		if(len>12 && len<c->body_r+36 && !circle_hits_wall(land(now-1).map,c->body_r+34,ir(here.x),ir(here.y))) {
			Vec other=here-push.unit(2*c->body_r);
			int owner=-1; double first=1e30,second=1e30;
			for(int k=0;k<n;++k) if(people[k].active) {
				double nearestModel=1e30;
				for(const Model& m:people[k].model) nearestModel=std::min(nearestModel,(m.b[0].point()-other).sq());
				if(nearestModel<first) {second=first;first=nearestModel;owner=k;}
				else second=std::min(second,nearestModel);
			}
			if(owner>=0 && first<3450*3450 && (second>2400*2400 || first<0.18*second)) {
				contactTime[owner]=now; contactPos[owner]=other;
			}
		}
		for(int k=0;k<n;++k) {
			Person& e=people[k];
			int age=now-contactTime[k];
			if(!e.active || age>=lag) continue;
			for(Model& m:e.model) {
				Body base=age?m.history[lag-age]:m.b[0];
				base.x=ir(contactPos[k].x); base.y=ir(contactPos[k].y);
				for(int j=-age;j<FUTURE;++j) {
					Body& current=j<0?m.history[lag+j]:m.b[j];
					const Body& next=j+1<0?m.history[lag+j+1]:m.b[j+1];
					Vec intent=next.speed()*(1./c->run_v);
					if(intent.sq()>1) intent=intent.unit();
					current=base; predictStep(base,intent,now+j);
				}
				m.b[FUTURE]=base;
			}
			e.dist=(e.model[0].b[0].point()-here).len(); e.confidence=1;
			if(e.enemy && (focus<0 || e.dist<nearest+300)) { nearest=e.dist; focus=k; }
		}
	}
	// Trace closed swept segments, including the stationary part of a returning dart.
	Line fly(Dart& d,Vec owner,Vec oldOwner,int t) const {
		if(!dart_flying(d.st)) return {};
		i64 speed=dart_step_len(*c,d);
		i64 x=d.x,y=d.y,st=d.st; Vec a=pos(d);
		bool caught=false;
		if(st==D_OUT) {
			speed=imin(speed,d.left); d.left-=speed;
			x+=rdiv(d.vx*speed,1000); y+=rdiv(d.vy*speed,1000);
		} else if(speed) {
			i64 dx=ir(owner.x)-x,dy=ir(owner.y)-y;
			i64 len=(i64)std::sqrt(double(dx*dx+dy*dy));
			if(len<=speed) { x=ir(owner.x); y=ir(owner.y); caught=true; }
			else { x+=rdiv(dx*speed,len); y+=rdiv(dy*speed,len); }
		}
		i64 hx,hy;
		bool hitWall=(st!=D_CALL || !c->recall_wall) && seg_wall(land(t).map,d.x,d.y,x,y,hx,hy);
		if(hitWall) { x=hx; y=hy; }
		d.x=x; d.y=y; d.age++;
		Vec end=pos(d);
		if(hitWall) d.st=D_GROUND;
		else if(st==D_OUT && d.left<=0) { d.st=D_BACK; d.age=0; d.vx=d.vy=0; }
		else if(st!=D_OUT && (caught || segmentSq(a-oldOwner,end-owner)<=c->catch_r*c->catch_r)) d.st=D_HAND;
		return {a,end,true};
	}
	void knownDart(int k,int model,double weight) {
		Dart d=obs->d[k];
		const Player& p=obs->p[k];
		if(!dart_flying(d.st) && p.st!=S_THROW && p.st!=S_RECALL) return;
		Threat h; h.known=true; h.weight=weight; h.owner=k;
		h.returning=d.st==D_BACK || d.st==D_CALL || d.st==D_RISE;
		bool any=false;
		for(int j=-lag;j<HORIZON;++j) {
			Vec a,b;
			if(people[k].active) { a=prediction(k,j,model).point(); b=prediction(k,j+1,model).point(); }
			else a=b=pos(p);
			if(j+lag+1==p.timer && p.st==S_THROW && d.st==D_HAND) {
				d.st=D_OUT; d.left=c->range; d.age=0; d.x=ir(b.x); d.y=ir(b.y); d.vx=p.ax; d.vy=p.ay;
				continue;
			}
			if(j+lag+1==p.timer && p.st==S_RECALL && d.st==D_RISE) { d.st=D_CALL; d.age=0; }
			Line s=fly(d,b,a,now+j);
			if(s.on && d.st==D_HAND) people[k].ready=std::min(people[k].ready,j+1);
			if(j>=0 && s.on) { h.s[j]=s; any=true; }
			if(j<0 && s.on) {
				const auto& old=history[(now+j)%HIST];
				const auto& next=history[(now+j+1)%HIST];
				if(old.me.st==S_SLASH && old.me.timer==1 && c->block) {
					Vec delta=s.a-pos(next.me);
					if(delta.len()<=c->slash_reach && delta.dot(vec(old.me.ax,old.me.ay))>=c->block_cos*delta.len() && !wall(pos(next.me),s.a,now+j)) return;
				}
				if(dart_flying(old.dart.st) && next.dart.st==D_GROUND && (pos(next.dart)-s.b).len()<c->dart_v+2*c->dart_r) {
					int pickup=int(std::ceil(std::max(0.,(b-pos(next.dart)).len()-c->pick_r-350)/c->run_v));
					people[k].ready=std::min(people[k].ready,j+1+pickup);
					return;
				}
			}
		}
		if(any) threats.push_back(h);
	}
	bool hiddenFrom(int k,int t) const {
		const Player& p=history[std::clamp(t,0,now)%HIST].me;
		if(p.expose || dart_flying(history[std::clamp(t,0,now)%HIST].dart.st)) return false;
		return cell_of_point(*c,gi->M(),p.x,p.y,t)==C_GRASS && (pos(p)-prediction(k,std::clamp(t-now,-lag,FUTURE)).point()).len()>c->see_r;
	}
	void imagined(int k) {
		const Person& e=people[k];
		if(e.ready>=HORIZON-3 || !e.enemy || e.dist>c->range+3800) return;
		int start=std::max(e.ready,-lag);
		if(e.observed.st!=S_FREE) start=std::max(start,int(e.observed.timer)-lag);
		if(start>=HORIZON-3) return;
		double interest=1;
		for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
			double dist=(prediction(q,0).point()-prediction(k,0).point()).len();
			if(dist<e.dist-700) interest=std::min(interest,0.48);
		}
		const int shots[4]={start,start+2,start+5,start+9};
		const array<double,6> prior={0.19,0.12,0.14,0.15,0.12,0.28};
		array<double,6> weights{};
		double total=0;
		for(int a=0;a<6;++a) {
			weights[a]=prior[a]*std::exp(5.5*learned[k].aimSkill[a]); total+=weights[a];
		}
		for(int u=0;u<4;++u) for(int m=0;m<(obs->p[k].vis?1:n>4?2:4);++m) {
			double place=obs->p[k].vis?1:fog[k].weight[m];
			if(place<0.055) continue;
			int at=shots[u], seen=std::clamp(now+at-int(c->delay),0,now);
			if(at+c->throw_pre>=HORIZON) continue;
			Vec origin=prediction(k,at,m).point();
			Vec self=selfAt(seen);
			double distance=(self-origin).len();
			if(distance>c->range+2400) continue;
			bool hidden=hiddenFrom(k,seen);
			array<Vec,6> dirs{}; array<double,6> mass{}; int count=0;
			for(int a=0;a<6;++a) {
				Vec target=a==5 && n<=4 && (m==0 || place>0.25)?modeledAim(origin,seen,distance/(0.81*c->dart_v)):
					priorAim(std::min(a,4),seen,distance/(0.81*c->dart_v));
				Vec dir=(target-origin).unit();
				int i=0; while(i<count && dirs[i].dot(dir)<0.9987) ++i;
				if(i==count) dirs[count++]=dir;
				mass[i]+=weights[a]/total;
			}
			for(int a=0;a<count;++a) {
				Vec dir=dirs[a]*1000;
				Vec release=origin+prediction(k,at,m).speed()*(0.40*c->throw_pre);
				Dart d; d.st=D_OUT; d.x=ir(release.x); d.y=ir(release.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
				Threat h; h.owner=k;
				h.signal=at+int(c->delay)+1;
				h.weight=interest*place*(hidden?0.14:1.0)*(u==0?0.34:u==1?0.26:u==2?0.23:0.17)*mass[a];
				bool any=false;
				for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
					Line line=fly(d,origin,origin,now+j);
					double possible=c->run_v*(j+1)+c->dash_t*(c->dash_v-c->run_v)+dartRadius+600;
					if(j>=0 && segmentSq(line.a-here,line.b-here)<possible*possible) { h.s[j]=line; any=true; }
				}
				if(any) threats.push_back(h);
			}
		}
	}

	void crossfire(int k) {
		const Person& shooter=people[k];
		if(n!=4 || !shooter.active || shooter.ready>=6 || shooter.occupied<0.15) return;
		int first=std::max(-lag,shooter.ready);
		if(shooter.observed.st!=S_FREE) first=std::max(first,int(shooter.observed.timer)-lag);
		for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
			for(int at: {first,first+3,first+6}) {
				if(at+c->throw_pre>=HORIZON) continue;
				Vec origin=prediction(k,at).point(),target=prediction(q,at+3).point();
				Vec v=target-origin;
				if(v.len()>c->range+1300 || (here-origin).dot(v)<0 || std::abs((here-origin).dot(v.unit().left()))>3400) continue;
				Vec dir=v.unit(1000);
				Dart d; d.st=D_OUT; d.x=ir(origin.x); d.y=ir(origin.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
				Threat h; h.owner=k; h.signal=at+int(c->delay)+1; h.weight=0.18*shooter.occupied;
				bool any=false;
				for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
					Line s=fly(d,origin,origin,now+j);
					if(j>=0) { h.s[j]=s; any=true; }
				}
				if(any) threats.push_back(h);
			}
		}
	}

	void prepareRush(int k) {
		const Person& e=people[k];
		if(!e.active || !e.enemy || e.dist>7600) return;
		const Player& p=e.observed;
		int pre=int(c->dash_pre), travel=int(c->dash_t);
		int total=int(c->dash_pre+c->dash_t+c->dash_post);
		bool known=p.st==S_DASH;
		for(int seed=0;seed<(known?1:3);++seed) {
			int at=known? -lag-(total-int(p.timer)) : -lag+int(p.cd)+seed*4;
			if(!known && p.st!=S_FREE) at=std::max(at,int(p.timer)-lag);
			if(at+pre+3>=HORIZON) continue;
			int seen=std::clamp(now+at-int(c->delay),0,now);
			Vec origin=known?pos(p):prediction(k,at).point();
			if(known) {
				int moved=std::clamp(total-int(p.timer)-pre,0,travel);
				origin=origin-vec(p.ax,p.ay)*(double(moved)*c->dash_v/1000);
			}
			if(!known && (origin-selfAt(seen)).len()>5700) continue;
			for(int m=0;m<(known?1:2);++m) {
				Vec d=known?vec(p.ax,p.ay).unit():(selfAt(seen)+vel(history[seen%HIST].me)*(m?5.:0.)-origin).unit();
				for(int move=1;move<travel;++move) {
					int hit=at+pre+move+int(c->slash_pre)-1;
					if(hit<0 || hit>=HORIZON) continue;
					Vec point=origin+d*((move+1)*c->dash_v);
					if(pit(point,now+hit) || wall(origin,point,now+hit)) continue;
					int sight=std::clamp(now+hit-int(c->slash_pre)-int(c->delay)+1,0,now);
					Vec aim=(selfAt(sight)-point).unit();
					double w=known?1.0:(m?0.38:0.62)*(seed?0.32:0.36);
					if(!known && hiddenFrom(k,seen)) w*=0.28;
					rushes.push_back({point,aim,d,w,k,hit});
				}
			}
		}
	}

	array<double,FUTURE+1> flight{};
	struct Shot { Vec dir; double quality=0; int target=-1; };
	void prepareEvasion(int k) {
		Person& e=people[k];
		int react=std::min(FUTURE-1,int(c->delay)+1);
		for(int m=0;m<MODES;++m) {
			Vec side=(e.model[m].b[react].point()-here).unit().left();
			for(int option=0;option<4;++option) {
				Body b=e.model[m].b[react];
				if(b.st==S_RECALL) { b.st=S_FREE; b.timer=0; }
				Evasion& ev=e.evade[m][option];
				Vec move=option%2?side:side*(-1);
				ev.point[react]=b.point();
				bool canDash=option>=2 && e.observed.cd<=lag+react;
				for(int j=react;j<FUTURE;++j) {
					if(canDash && b.st==S_FREE) {
						begin(b,A_DASH,move,e.hand); canDash=false;
					}
					predictStep(b,move,now+j);
					ev.point[j+1]=b.point();
				}
			}
		}
	}
	double testAim(int k,Vec origin,Vec aim,double cutoff) const {
		const Person& e=people[k];
		double sum=0;
		int begin=int(c->throw_pre);
		const int react=int(c->delay)+1;
		for(int m=0;m<MODES;++m) {
			const Model& model=e.model[m];
			double natural=0,early=0,parry=0;
			array<double,4> evasive{};
			auto contact=[&](Vec a,Vec b) {
				double d2=segmentSq(a,b);
				if(d2>(dartRadius+180)*(dartRadius+180)) return 0.;
				return sat((dartRadius+180-std::sqrt(d2))/340);
			};
			for(int j=begin;j<FUTURE;++j) {
				double a=flight[j],b=std::min(cutoff,flight[j+1]);
				if(a>cutoff || b<a || a>=c->range) break;
				Vec from=origin+aim*a, to=origin+aim*b;
				const Body& p=model.b[j];
				double cover=contact(from-p.point(),to-model.b[j+1].point());
				natural=std::max(natural,cover);
				if(j<react) early=std::max(early,cover);
				else {
					for(int u=0;u<4;++u) {
						const auto& ep=e.evade[m][u].point;
						evasive[u]=std::max(evasive[u],contact(from-ep[j],to-ep[j+1]));
					}
					int canStart=j+1-int(c->slash_pre);
					if(c->block && canStart>=react && e.ready<=canStart && model.b[canStart].st==S_FREE) {
						Vec base=model.b[canStart].point();
						double sep=(from-base).len();
						if(sep<=c->slash_reach+200) {
							double chance=sat((c->slash_reach+200-sep)/420);
							parry=std::max(parry,chance);
						}
					}
				}
			}
			double average=0,least=1;
			for(double q:evasive) { average+=q*0.25; least=std::min(q,least); }
			double distracted=e.occupied*0.19;
			double late=((0.44+distracted)*natural+(0.29-0.4*distracted)*average+(0.27-0.6*distracted)*least)
				*(1-(0.58-0.18*e.occupied)*parry);
			sum+=model.w*(e.enemy?std::max(early,late):std::max(natural,average));
		}
		return sum;
	}
	Shot aimShot(Vec origin) const {
		Shot result;
		for(int k=0;k<n;++k) {
			const Person& e=people[k];
			if(!e.active || !e.enemy || e.dist>c->range+3500 || e.confidence<0.17) continue;
			array<Vec,30> dirs{};
			int count=0;
			auto add=[&](Vec v) {
				v=v.unit();
				if(v.sq()<0.5) return;
				for(int i=0;i<count;++i) if(dirs[i].dot(v)>0.99985) return;
				if(count<(int)dirs.size()) dirs[count++]=v;
			};
			Vec average{};
			for(int m=0;m<MODES;++m) {
				const Model& model=e.model[m];
				double error=1e30; Vec best;
				for(int j=int(c->throw_pre)+1;j<=FUTURE && flight[j-1]<c->range;++j) {
					Vec delta=model.b[j].point()-origin;
					double dd=std::abs(flight[j]-delta.len());
					if(dd<error) { error=dd; best=delta; }
				}
				add(best); average=average+best.unit()*model.w;
			}
			add(average);
			add(e.model[0].b[0].point()-origin);
			add(average+average.left()*0.085); add(average-average.left()*0.085);
			for(int m: {0,1,8}) for(int u=0;u<2;++u) {
				Vec at{}; double err=1e30;
				for(int j=int(c->delay)+2;j<=FUTURE && flight[j-1]<c->range;++j) {
					Vec d=e.evade[m][u].point[j]-origin;
					double delta=std::abs(d.len()-flight[j]);
					if(delta<err) {err=delta; at=d;}
				}
				add(at);
			}
			for(int i=0;i<count;++i) {
				Vec aim=dirs[i],end=origin+aim*double(c->range);
				i64 hx,hy;
				double cutoff=c->range;
				if(seg_wall(land(now).map,ir(origin.x),ir(origin.y),ir(end.x),ir(end.y),hx,hy))
					cutoff=std::min(cutoff,(vec(hx,hy)-origin).len());
				if(cutoff<100) continue;
				double v=testAim(k,origin,aim,cutoff)*e.confidence;
				for(int q=0;q<n;++q) {
					if(q==k || !people[q].active || people[q].dist>c->range+2200) continue;
					Vec rel=prediction(q,0).point()-origin;
					double along=rel.dot(aim);
					if(along < -600 || along>cutoff+2000 || std::abs(rel.dot(aim.left()))>3400) continue;
					v+=testAim(q,origin,aim,cutoff)*(people[q].enemy?0.30:-1.8)*people[q].confidence;
				}
				// A distant wall impact strands the dart outside immediate pickup range.
				if(cutoff<c->range-10 && cutoff>c->pick_r+200) v-=0.042;
				if(v>result.quality) result={aim,v,k};
			}
		}
		return result;
	}
	double positionValue(Vec q,int dt,bool picked=false) const {
		const Terrain& z=land(now+dt);
		double room=z.sample(z.room,q)/1000;
		double center=z.sample(z.core,q)/1000;
		double late=sat((now-c->col_start+75)/110.);
		double v=-(0.72+0.92*late)*center + 0.9*std::min(1.7,room);
		v+=(1.0+2.4*flank)*terrain[strategyPhase].sample(strategy,q);
		if(room<0.38) v-=1.65*(0.38-room);
		int cell=cell_of_point(*c,gi->M(),ir(q.x),ir(q.y),now+dt);
		int wave=gi->M().wave(cell_index(ir(q.x)),cell_index(ir(q.y)));
		i64 fall=wave_fall_step(*c,wave);
		if(fall>=0) v-=17*sat(1-(fall-now-dt)/36.);
		bool armed=obs->my_dart().st==D_HAND || picked;
		double near=100,second=100, distFocus=0;
		for(int k=0;k<n;++k) {
			if(!people[k].active) continue;
			Vec en=prediction(k,dt).point();
			double dist=(q-en).len()/1000.;
			if(!people[k].enemy) { v-=1.5*std::max(0.,1.8-dist); continue; }
			if(dist<near) { second=near; near=dist; } else second=std::min(second,dist);
			if(k==focus) distFocus=dist;
			if(people[k].ready<=dt+1) v-=(armed?1.55:2.65)*std::max(0.,(armed?2.55:4.65)-dist);
			if(n==2 && armed && k==focus && obs->d[k].st==D_GROUND && dist<8.0) {
				Vec item=pos(obs->d[k]);
				double enemyWalk=(en-item).len()/1000.;
				double myWalk=(q-item).len()/1000.;
				double open=!wall(q,item,now+dt) && !wall(q,en,now+dt)?1.:0.35;
				double guard=sat((enemyWalk-1.2)/2.6)*sat((7.-enemyWalk)/2.);
				v+=2.3*open*guard*sat((enemyWalk+0.6-myWalk)/2.2);
			}
			if(people[k].ready>dt-1 && dist<5.15) {
				Vec dir=q-en;
				double danger=pitBehind(q,dir,now+dt);
				double nearKick=sat((5.15-dist)/2.9);
				double cost=n==2?3.1+7.3*late:2.4+5.8*late;
				v-=cost*danger*nearKick;
				if(!armed && dist<4.6) v+=(1.7+2.3*late)*pitBehind(en,dir*(-1),now+dt)*nearKick;
			}
		}
		if(focus>=0) {
			double range=people[focus].ready<dt+3?4.0:2.6-1.2*pressure;
			if(armed) v-=(enemies>1?0.67+0.95*pressure:1.38+2.35*pressure)*std::max(0.,distFocus-range);
			if(!armed && obs->my_dart().st!=D_GROUND && obs->my_dart().st!=D_RISE)
				v-=0.38*std::max(0.,distFocus-6.0);
		}
		if(enemies>1) v-=1.55*std::max(0.,5.8-second);
		if(cell==C_GRASS && near>c->see_r/1000.) {
			v+=armed?1.7:0.55;
			if(obs->me().expose<=dt && armed) v+=0.8;
		}
		const Dart& d=obs->my_dart();
		if(!picked && (d.st==D_GROUND || d.st==D_RISE)) {
			double dist=(pos(d)-q).len()/1000.;
			v-=recovery*1.42*std::min(6.0,std::max(0.,dist-c->pick_r/1000.));
		}
		return v;
	}

	struct Path {
		array<Vec,HORIZON+1> p{};
		array<int,HORIZON+1> st{};
		double terrainCost=0;
		int pickup=99;
	};
	Path routePath(const Route& r) const {
		Path path;
		Body b(obs->me());
		bool hand=obs->my_dart().st==D_HAND;
		if(b.st==S_RECALL && r.action!=A_RECALL && (r.move.sq()>0 || r.action)) { b.st=S_FREE; b.timer=0; }
		begin(b,r.action,r.aim,hand);
		Vec move=r.move;
		path.p[0]=here; path.st[0]=b.st;
		for(int j=0;j<HORIZON;++j) {
			if(r.turn==j) move=r.after;
			if(r.follow==j) begin(b,A_MELEE,{1,0},hand);
			Body old=b;
			if(!advance(b,move,now+j)) {
				bool locked=(old.st!=S_FREE && old.st!=S_THROW && old.st!=S_THROWN);
				if(j==0 || locked) path.terrainCost=std::max(path.terrainCost,280.0-4*j);
				else path.terrainCost=std::max(path.terrainCost, std::max(0.,(6.0-j)*0.73));
				b=old; move={};
				if(!advance(b,move,now+j)) { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
			}
			path.p[j+1]=b.point(); path.st[j+1]=b.st;
			if(obs->my_dart().st==D_GROUND && path.pickup>j && (b.point()-pos(obs->my_dart())).sq()<=c->pick_r*c->pick_r)
				path.pickup=j;
		}
		return path;
	}
	double meleeValue(const Path& p,Vec aim,int hit,bool armed) const {
		if(hit<1 || hit>HORIZON) return 0;
		Vec self=p.p[hit];
		double result=0;
		for(int k=0;k<n;++k) {
			const Person& e=people[k];
			if(!e.active || e.dist>7500) continue;
			double score=0;
			for(int m=0;m<MODES;++m) {
				const Body& b=e.model[m].b[hit];
				Vec delta=b.point()-self;
				double d=delta.len();
				double reach=armed?c->slash_reach:c->kick_reach;
				if(d>reach+270 || (!armed && kickProtected(e.model[m].b[hit-1]))) continue;
				if(d>c->body_r && delta.dot(aim)<d*(armed?c->slash_cos:c->kick_cos)/1000.) continue;
				if(wall(self,b.point(),now+hit-1)) continue;
				double late=sat((now-c->col_start+10)/90.);
				double strength=armed?32.0+13.0*pressure:12.2+5.0*late;
				if(!armed) {
					strength+=(15+6*late)*pitBehind(b.point(),delta,now+hit);
					if(b.st==S_DASH || b.st==S_RECALL || b.st==S_SLASHED || b.st==S_KICKED) strength+=2.2;
				}
				score+=strength*sat((reach+220-d)/440)*e.model[m].w;
			}
			result+=score*(e.enemy?e.confidence:-1.8);
		}
		return result;
	}
	Vec meleeAim(const Path& p,int hit) const {
		if(focus<0) return {1,0};
		Vec sum{}; double best=-1;
		for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
			Vec v{}; double w=0;
			for(const Model& m:people[k].model) {
				Vec d=m.b[hit].point()-p.p[hit];
				double factor=m.w*sat((c->slash_reach+750-d.len())/800);
				v=v+d.unit()*factor; w+=factor;
			}
			w*=people[k].confidence;
			if(w>best) { best=w; sum=v; }
		}
		Vec aim=sum.unit();
		return aim.sq()>0.5?aim:(prediction(focus,0).point()-here).unit();
	}
	double evaluate(Route r,const Shot& shot) const {
		Path path=routePath(r);
		double value=-path.terrainCost;
		value+=0.20*positionValue(path.p[3],3,path.pickup<3)+0.40*positionValue(path.p[7],7,path.pickup<7)
			+0.40*positionValue(path.p[HORIZON],HORIZON,path.pickup<HORIZON);
		bool armed=obs->my_dart().st==D_HAND;
		if(path.pickup<99 && r.action!=A_RECALL) value+=4.3-0.19*path.pickup;
		bool strike=r.action==A_MELEE || r.follow>=0;
		bool slash=strike && armed;
		int hit=(armed?int(c->slash_pre):int(c->kick_pre))+std::max(0,r.follow);
		Vec strikeAim=r.follow>=0?meleeAim(path,hit):r.aim;
		if(r.parry>=0) strikeAim=(threats[r.parry].s[hit-1].a-path.p[hit]).unit();
		double melee=0;
		if(strike) {
			melee=meleeValue(path,strikeAim,hit,armed);
			double discount=1/(1+0.085*std::max(0,r.follow));
			value+=discount*melee-(armed?4.1:3.7);
		}
		if(r.action==A_THROW) {
			double need=n==2?0.29:enemies>1?0.235:0.27;
			if(shot.target>=0) {
				const Person& target=people[shot.target];
				if(target.ready>4) need-=n==2?0.083:0.065;
				else need+=0.20*sat((target.dist-3700)/2200);
				if(target.hand && learned[shot.target].parries) need+=0.13*sat((target.dist-3400)/1750.);
				need-=0.075*target.occupied;
				if(target.observed.st!=S_STUN) need+=0.12*sat((now-c->col_start)/90.);
				if(shot.target==focus && target.observed.st!=S_STUN)
					need+=0.15*pressure*sat((target.dist-2100)/1900);
			}
			value+=24*(shot.quality-(n==2?1.32:1.28)*need);
		}
		if(r.action==A_DASH) {
			value-=1.85-1.1*pressure;
			if(focus>=0 && people[focus].ready<7 && nearest<7900 && !hiddenFrom(focus,now)) value-=4.8;
		}
		if(r.action==A_RECALL) {
			double dist=(pos(obs->my_dart())-here).len()/1000.;
			value+=std::min(6.4,1.2+0.85*dist)+1.6*(1-recovery);
			if(obs->me().st==S_RECALL) value+=(c->recall_pre-obs->me().timer)*0.55;
			if(focus>=0 && people[focus].hand && nearest<6500 && !wall(here,prediction(focus,0).point(),now))
				value-=1.5;
		}
		array<Line,HORIZON> own{};
		{
			Dart d=obs->my_dart();
			int start=0;
			if(r.action==A_THROW || obs->me().st==S_THROW) {
				start=int(r.action==A_THROW?c->throw_pre:obs->me().timer);
				d.x=ir(path.p[start].x); d.y=ir(path.p[start].y);
				d.st=D_OUT; d.left=c->range; d.age=0;
				Vec aim=r.action==A_THROW?r.aim:vec(obs->me().ax,obs->me().ay)*0.001;
				d.vx=ir(aim.x*1000); d.vy=ir(aim.y*1000);
			} else if(r.action==A_RECALL) {
				start=int((obs->me().st==S_RECALL?obs->me().timer:c->recall_pre)-1);
				d.st=D_CALL; d.age=0;
			}
			array<double,MAXP> returnHit{};
			for(int j=start;j<HORIZON && dart_flying(d.st);++j) {
				bool back=d.st==D_BACK || d.st==D_CALL;
				own[j]=fly(d,path.p[j+1],path.p[j],now+j);
				if(back) {
					for(int k=0;k<n;++k) if(people[k].active) {
						double hitProb=0;
						for(int m: {0,1,2,3,4}) {
							const Model& model=people[k].model[m];
							double d2=segmentSq(own[j].a-model.b[j].point(),own[j].b-model.b[j+1].point());
							if(d2<(dartRadius+320)*(dartRadius+320))
								hitProb+=model.w*sat((dartRadius+320-std::sqrt(d2))/460);
						}
						returnHit[k]=std::max(returnHit[k],hitProb/(1+0.04*j));
					}
					if(d.st==D_HAND) value+=1.4*(1-j/double(HORIZON));
				}
			}
			for(int k=0;k<n;++k) value+=returnHit[k]*(people[k].enemy?12.0:-24.0);
		}
		array<array<double,HORIZON+1>,MAXP> defeated{};
		array<double,MAXP> interrupted{};
		if(strike || dart_flying(obs->my_dart().st) || r.action==A_THROW || r.action==A_RECALL) {
			for(int k=0;k<n;++k) {
				const Person& e=people[k];
				if(!e.active || !e.enemy || e.dist>c->range+2100) continue;
				for(const Model& m:e.model) {
					double prev=0;
					for(int j=0;j<HORIZON;++j) {
						double chance=0;
						if(own[j].on) {
							double d2=segmentSq(own[j].a-m.b[j].point(),own[j].b-m.b[j+1].point());
							if(d2<(dartRadius+110)*(dartRadius+110)) {
								double react=(j<=c->delay || m.b[j].st==S_STUN)?0.92:0.55;
								chance=react*sat((dartRadius+110-std::sqrt(d2))/270);
							}
						}
						if(slash && j+1==hit) {
							Vec d=m.b[hit].point()-path.p[hit];
							double len=d.len();
							if(len<c->slash_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->slash_cos/1000.) &&
								!wall(path.p[hit],m.b[hit].point(),now+j))
								chance=std::max(chance,0.98*sat((c->slash_reach+170-len)/320));
						}
						if(strike && !armed && j+1==hit && !kickProtected(m.b[j])) {
							Vec d=m.b[hit].point()-path.p[hit];
							double len=d.len();
							if(len<c->kick_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->kick_cos/1000.) &&
								!wall(path.p[hit],m.b[hit].point(),now+j))
								interrupted[k]+=m.w*sat((c->kick_reach+170-len)/320);
						}
						prev=std::max(prev,chance);
						defeated[k][j+1]+=m.w*prev;
					}
				}
			}
		}
		double speculative=0;
		array<double,MAXP> maxKnown{},meanKnown{},blockReward{};
		for(const Threat& h:threats) {
			double worst=0;
			for(int j=0;j<HORIZON;++j) {
				const Line& line=h.s[j];
				if(!line.on) continue;
				if(slash && j+1==hit && c->block) {
					Vec delta=line.a-path.p[j+1];
					double d=delta.len();
					if(d<=c->slash_reach && delta.dot(strikeAim)>=d*c->block_cos/1000. && !wall(line.a,path.p[j+1],now+j)) {
						if(h.known) {
							double retrieve=people[h.owner].active?(prediction(h.owner,j).point()-line.a).len():0.;
							double reward=(9.5+8.9*sat((retrieve-900)/3500))/(1+0.095*std::max(0,r.follow));
							blockReward[h.owner]+=reward*h.weight;
						}
						break;
					}
				}
				bool clash=c->clash && own[j].on && (own[j].a-line.a).sq()>4*c->dart_r*c->dart_r &&
					segmentSq(own[j].a-line.a,own[j].b-line.b)<=4*c->dart_r*c->dart_r;
				double d2=segmentSq(line.a-path.p[j],line.b-path.p[j+1]);
				if(clash) {
					if((line.a-path.p[j]).len()>dartRadius+c->dart_v*0.72) break;
				}
				double pad=h.known?(h.returning?620:300):430;
				if(d2<(dartRadius+pad)*(dartRadius+pad)) {
					double d=std::sqrt(d2);
					double risk;
					if(h.known) {
						risk=d<=dartRadius ? 1+0.30*sat((dartRadius-d)/350) : 0.65*sat((dartRadius+pad-d)/pad);
						risk*=118./(1+0.15*j);
					} else {
						int freeTicks=0;
						for(int u=std::max(0,h.signal);u<=j;++u)
							if(path.st[u]==S_FREE || path.st[u]==S_RECALL) ++freeTicks;
						double reaction=freeTicks<=1?1.:freeTicks==2?0.85:freeTicks==3?0.54:0.31;
						risk=(enemies>1?48.:46.)*reaction*sat((dartRadius+pad-d)/(pad+250))/(1+0.055*j);
					}
					if(enemies==1) risk*=1-0.92*defeated[h.owner][j];
					else if(!h.known) risk*=1-0.8*defeated[h.owner][std::clamp(h.signal-int(c->delay)-1,0,HORIZON)];
					if(!h.known && h.signal-c->delay-1>=hit) risk*=1-0.96*interrupted[h.owner];
					worst=std::max(worst,risk);
				}
				if(clash) break;
			}
			if(h.known) { maxKnown[h.owner]=std::max(maxKnown[h.owner],worst); meanKnown[h.owner]+=h.weight*worst; }
			else speculative+=h.weight*worst;
		}
		for(int k=0;k<n;++k) value+=blockReward[k]-0.48*maxKnown[k]-0.52*meanKnown[k];
		value-=speculative;
		array<double,MAXP> rushRisk{};
		for(const Rush& x:rushes) {
			Vec d=path.p[x.time+1]-x.center;
			if(d.sq()>(c->slash_reach+450)*(c->slash_reach+450)) continue;
			double len=d.len();
			double cone=x.aim.dot(d)/std::max(1.,len);
			double aimFactor=0.35+0.65*sat((cone+0.15)/0.65);
			double risk=sat((c->slash_reach+420-len)/830)*aimFactor/(1+0.09*x.time);
			bool blade=people[x.owner].ready<=x.time;
			if(!blade) {
				bool lethal=pitBehind(path.p[x.time+1],d,now+x.time+1);
				risk*=lethal?1.65:people[x.owner].ready<x.time+c->kick_stun?1.05:0.55;
			}
			risk*=1-0.9*defeated[x.owner][x.time];
			if(x.time>=hit) risk*=1-0.94*interrupted[x.owner];
			if(!blade && (r.action==A_RECALL || path.st[x.time]==S_RECALL)) risk*=1.55;
			if(slash && hit<=x.time+1 && hit>=x.time-2) {
				int ahead=x.time+1-hit;
				double slide=ahead==0?0:ahead==1?c->dash_v-2*c->acc:ahead==2?2*c->dash_v-3*c->acc:3*c->dash_v-3*c->acc;
				Vec counter=x.center-x.heading*std::max(0.,slide)-path.p[hit];
				double l=counter.len();
				if(counter.dot(strikeAim)>=l*c->slash_cos/1000. && l<c->slash_reach) risk*=blade&&ahead==0?0.58:0.13;
			}
			rushRisk[x.owner]=std::max(rushRisk[x.owner],risk*x.weight);
		}
		for(int k=0;k<n;++k) value-=rushRisk[k]*25.;
		for(int k=0;k<n;++k) {
			const Person& e=people[k];
			if(!e.active || !e.enemy || e.dist>8000) continue;
			double risk=0;
			for(int m: {0,1,2}) {
				const Model& model=e.model[m];
				double worst=0;
				for(int j=1;j<=HORIZON;++j) {
					const Body& opponent=model.b[j];
					if(opponent.st==S_STUN || opponent.st==S_SLASHED || opponent.st==S_KICKED) continue;
					bool blade=e.ready<=j-int(c->slash_pre);
					Vec d=path.p[j]-opponent.point();
					double d2=d.sq(); double reach=c->slash_reach;
					if(d2>(reach+550)*(reach+550)) continue;
					if(wall(path.p[j],opponent.point(),now+j-1)) continue;
					double strength=blade?29.:10.;
					if(!blade) {
						if(pitBehind(path.p[j],d,now+j)) strength=31.;
						else if(e.ready<j+c->kick_stun) strength=22.;
					}
					double danger=sat((reach+550-std::sqrt(d2))/720)*strength/(1+0.09*j);
					if(strike && j>=hit) {
						Vec target=model.b[hit].point()-path.p[hit];
						double l=target.len();
						if(l<reach+150 && strikeAim.dot(target)>=0.48*l) {
							danger*=1-0.86*sat((reach+150-l)/340);
						}
					}
					if(r.action==A_THROW && j>=c->throw_pre+1) {
						bool connected=false;
						for(int i=int(c->throw_pre);i<j;++i) if(own[i].on &&
							segmentSq(own[i].a-model.b[i].point(),own[i].b-model.b[i+1].point())<dartRadius*dartRadius) { connected=true; break; }
						if(connected) danger*=0.22;
					}
					danger*=1-0.90*defeated[k][j-1];
					if(j>hit) danger*=1-0.95*interrupted[k];
					worst=std::max(worst,danger);
				}
				risk+=(m==0?0.46:m==1?0.25:0.29)*worst;
			}
			value-=risk*e.confidence;
		}
		if(focus>=0 && people[focus].ready<4 && nearest<7300 && !hiddenFrom(focus,now)) {
			Vec radial=(prediction(focus,0).point()-here).unit();
			value+=2.2*std::abs((path.p[4]-here).dot(radial.left()))/1000;
		}
		if(r.move.sq()>0) value+=0.08*r.move.dot(previousMove);
		if(r.turn>=0) value-=0.14;
		return value;
	}
	Action decide(const Obs& o) {
		wallSlides=0; obs=&o; now=int(o.t); lag=std::min(now,int(c->delay)); seat=o.seat;
		here=pos(o.me()); history[now%HIST].me=o.me(); history[now%HIST].dart=o.my_dart();
		Action result;
		if(!o.me().alive) return result;
		const auto started=std::chrono::steady_clock::now();
		const i64 cpuStart=thread_cpu_100ns();
		trackPeople();
		contactObservation();
		threats.clear(); rushes.clear();
		for(int k=0;k<n;++k) if(k!=seat) {
			bool multi=people[k].active && (obs->d[k].st==D_BACK || obs->d[k].st==D_CALL || obs->d[k].st==D_RISE
				|| (obs->d[k].st==D_OUT && obs->d[k].left<4000));
			if(multi) {
				knownDart(k,0,0.37); knownDart(k,1,0.20); knownDart(k,2,0.16);
				knownDart(k,3,0.095); knownDart(k,4,0.095); knownDart(k,5,0.08);
			} else knownDart(k,0,1);
			if(people[k].active) { imagined(k); prepareRush(k); crossfire(k); }
		}
		recovery=1;
		if(o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE) {
			Vec item=pos(o.my_dart()); double myDist=(item-here).len();
			recovery=1-0.64*sat((myDist-1900)/3200);
			for(int k=0;k<n;++k) if(people[k].active && people[k].enemy && people[k].ready<7) {
				double enDist=(item-prediction(k,1).point()).len();
				if(enDist<myDist+500 && enDist<3300) recovery*=0.45;
			}
			if(pit(item,now+3)) recovery*=0.62;
		}
		updateStrategy();
		pressure=0;
		if(focus>=0 && o.my_dart().st==D_HAND) {
			const Person& target=people[focus];
			pressure=sat((target.ready-3)/9.)*target.confidence;
			for(int k=0;k<n;++k) if(k!=focus && people[k].active && people[k].enemy && people[k].ready<7 &&
				people[k].dist<5900) pressure*=0.39;
		}
		bool armed=o.my_dart().st==D_HAND;
		bool free=o.me().st==S_FREE || o.me().st==S_RECALL;
		bool cancel=c->dash_slash && o.me().st==S_DASH && o.me().timer>c->dash_post && o.me().timer<=c->dash_t+c->dash_post;
		bool canMove=free || o.me().st==S_THROW || o.me().st==S_THROWN;
		if(!canMove && !cancel) { history[now%HIST].action=result; return result; }
		Route best;
		Shot shot;
		if(armed && free && focus>=0 && nearest<c->range+3500) {
			flight[0]=0;
			for(int j=0;j<FUTURE;++j) {
				i64 speed=j<c->throw_pre ? 0 : imax(c->dart_vmin,c->dart_v-(j-c->throw_pre)*c->dart_dec);
				flight[j+1]=std::min(double(c->range),flight[j]+speed);
			}
			for(int k=0;k<n;++k) if(people[k].active && people[k].dist<c->range+3500) prepareEvasion(k);
			shot=aimShot(here+vel(o.me())*(c->throw_move*0.01*c->throw_pre));
		}
		array<Route,5> beam{};
		int evaluated=0;
		bool budgetSpent=false;
		auto consider=[&](Vec move,int action=A_NONE,Vec aim=Vec{},int follow=-1,int parry=-1,int turn=-1,Vec after=Vec{}) {
			if(budgetSpent) return;
			if(++evaluated%12==0 && cpuStart>=0) {
				i64 used=thread_cpu_100ns()-cpuStart;
				// Leave part of the ranked tick budget for the duel search.
				if(used>=62000 && std::chrono::steady_clock::now()-started>=std::chrono::milliseconds(5)) {
					budgetSpent=true; return;
				}
			}
			Route r{move,aim,action};
			r.follow=follow; r.parry=parry; r.turn=turn; r.after=after;
			r.value=evaluate(r,shot);
			if(r.value>best.value) best=r;
			if(turn<0 && follow<0 && (action==A_NONE || action==A_THROW)) {
				for(int j=0;j<(int)beam.size();++j) {
					if(beam[j].value>=r.value) continue;
					for(int u=int(beam.size())-1;u>j;--u) beam[u]=beam[u-1];
					beam[j]=r; break;
				}
			}
		};
		vector<Vec> dirs;
		dirs.reserve(40); dirs.push_back({});
		int stride=n>4?4:2;
		for(int i=0;i<32;i+=stride) dirs.push_back(compass[i]);
		if(focus>=0) {
			Vec toward=(prediction(focus,2).point()-here).unit();
			dirs.push_back(toward); dirs.push_back(toward.left()); dirs.push_back(toward.left()*(-1));
			if(pressure>0.2) {
				dirs.push_back((prediction(focus,6,8).point()-here).unit());
				dirs.push_back((prediction(focus,7,2).point()-here).unit());
			}
		}
		dirs.push_back((home-here).unit());
		if(o.my_dart().st==D_GROUND) dirs.push_back((pos(o.my_dart())-here).unit());
		if(canMove && n<=4 && (flank>0.18 || (now>=c->col_start && land(now).wallNear[land(now).index(here)] &&
			land(now).room[land(now).index(here)]<600))) {
			for(int j=0;j<32;j+=4) {
				Vec d=compass[j]*0.52;
				consider(d);
				if(shot.target>=0) consider(d,A_THROW,shot.dir);
			}
		}
		for(size_t i=0;i<dirs.size();++i) {
			Vec d=dirs[i];
			if(canMove || !i || (cancel && i%2==0)) consider(d);
			if(free && focus>=0 && nearest<(armed?4700:3200) && n<=4 && i) {
				for(int delay: {2,4,6}) {
					Vec at=here+d*(c->run_v*delay);
					int impact=delay+int(armed?c->slash_pre:c->kick_pre);
					if((at-prediction(focus,impact).point()).sq()<2200*2200) consider(d,A_NONE,{},delay);
				}
			}
			if(armed && free && c->block) {
				int slot=-1,frame=-1; double priority=-1;
				for(int u=0;u<(int)threats.size();++u) {
					const Threat& h=threats[u];
					if(!h.known || h.weight<0.30) continue;
					for(int wait=1;wait<=6;++wait) {
						int j=wait+int(c->slash_pre)-1;
						if(j>=HORIZON || !h.s[j].on) continue;
						Vec intercept=here+d*(wait*c->run_v);
						double dist=(h.s[j].a-intercept).len();
						if(dist>c->slash_reach+120 || dist<dartRadius-260) continue;
						double score=1.0-std::abs(dist-0.78*c->slash_reach)/c->slash_reach-0.06*wait;
						if(score>priority) { priority=score; slot=u; frame=wait; }
					}
				}
				if(slot>=0) consider(d,A_NONE,{},frame,slot);
			}
			if(shot.target>=0 && (i<=1 || n<=4 || i%2==0)) consider(d,A_THROW,shot.dir);
			if(free && !o.me().cd && i) {
				consider(d,A_DASH,d);
				if(c->dash_slash && focus>=0 && nearest<6600 && (armed || people[focus].ready>2 || now>=c->col_start)) {
					for(int moved=1;moved<c->dash_t;++moved) {
						int follow=int(c->dash_pre)+moved;
						Vec expected=here+d*((moved+1)*c->dash_v);
						if((prediction(focus,follow).point()-expected).sq()<2700*2700)
							consider(d,A_DASH,d,follow);
					}
				}
			}
		}
		if((free||cancel) && (nearest<5000 || !threats.empty())) {
			Route r{{},{1,0},A_MELEE};
			Path p=routePath(r);
			int hit=int(armed?c->slash_pre:c->kick_pre);
			if(focus>=0) consider({},A_MELEE,meleeAim(p,hit));
			if(armed && c->block && hit>=1 && hit<=HORIZON) for(const Threat& h:threats)
				if(h.known && h.s[hit-1].on) consider({},A_MELEE,(h.s[hit-1].a-p.p[hit]).unit());
		}
		if(cancel && focus>=0 && nearest<6600) {
			int remaining=int(o.me().timer-c->dash_post);
			for(int delay=1;delay<remaining;++delay) consider({},A_NONE,{},delay);
		}
		if(!budgetSpent && canMove && n<=4 && nearest<9400) {
			auto shortlist=beam;
			for(const Route& r:shortlist) if(r.value>-1e15 && r.value>best.value-18) {
				for(int u=0;u<32;u+=4) consider(r.move,r.action,r.aim,-1,-1,4,compass[u]);
			}
		}
		if(free && c->recall && (o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE)) {
			consider({},A_RECALL);
			if(o.me().st==S_RECALL && o.me().timer<HORIZON-2)
				for(int i=0;i<32;i+=4) consider(compass[i],A_RECALL);
		}
		if(best.action==A_THROW && !budgetSpent) {
			Vec release=routePath(best).p[c->throw_pre];
			Shot corrected=aimShot(release);
			if(corrected.target>=0) best.aim=corrected.dir;
		}
		if(best.action!=A_RECALL) { result.mx=ir(best.move.x*1000); result.my=ir(best.move.y*1000); }
		result.ax=ir(best.aim.x*1000); result.ay=ir(best.aim.y*1000); result.act=best.action;
		previousMove=best.move;
		history[now%HIST].action=result;
		return result;
	}
};
}

}


namespace ranked_defense {
using namespace dart;

struct V {
	double x=0, y=0;
	V operator+(V v) const {return {x+v.x,y+v.y};}
	V operator-(V v) const {return {x-v.x,y-v.y};}
	V operator*(double f) const {return {x*f,y*f};}
	double dot(V v) const {return x*v.x+y*v.y;}
	double len() const {return std::sqrt(dot(*this));}
	V unit() const {double l=len(); return l>0 ? *this*(1/l) : V{};}
	V side() const {return {-y,x};}
};
template<class T> V pos(const T &p){return {double(p.x),double(p.y)};}
template<class T> V vel(const T &p){return {double(p.vx),double(p.vy)};}
static double clip(double a,double lo,double hi){return std::max(lo,std::min(hi,a));}
static double swept(V a,V b){
	V d=b-a; double q=d.dot(d);
	return (a+d*(q>0?clip(-a.dot(d)/q,0,1):0)).len();
}
static Action command(V m,int act=0,V aim={}){
	Action a;
	a.mx=std::lround(m.x*1000); a.my=std::lround(m.y*1000);
	a.ax=std::lround(aim.x*1000); a.ay=std::lround(aim.y*1000);
	a.act=act; return a;
}

// Each model starts at the delayed frame. Its sample at index zero is an
// estimate for the current frame. Positive indices are future steps.
constexpr int H=17, NMODEL=16, HISTORY=64;
struct Actor {
	bool valid=false, enemy=true, hidden=false;
	double weight[NMODEL]={0.31,0.12,0.20,0.07,0.07,0.13,0.10};
	V path[NMODEL][H+1]{}, oldpos{}, oldvel{};
	int armed=0, state=0, freeAfter=0; bool weapon[H+1]{},modelHand[NMODEL][H+1]{};
};
struct Trace {V a,b; int k,model; double confidence=1.;};
struct Bot {
	Config cf;
	Map live;
	int s=0,n=0,t=0,phase=-100,aliveEnemies=0;
	double reach=0,radius=0,kickTravel=0;
	Player memory[MAXP]{}, history[HISTORY]{};
	Dart histD[HISTORY]{};
	Action histA[HISTORY]{};
	int lastSeen[MAXP]{};
	Actor actor[MAXP]{};
	struct GrassTrack { int at=-1;std::vector<int> cells;V point[3];double span=30000; };
	GrassTrack grass[MAXP];
	struct Forecast {int category=-1, at=-1; V value[NMODEL];};
	Forecast pastForecast[MAXP][HISTORY]{};
	double skill[MAXP][4][NMODEL]{};
	V avgMove[MAXP]{};
	int enemyShotCount[MAXP]{},enemyDashes[MAXP]{},stillTime[MAXP]{};
	double farShot[MAXP]{};
	double leadFit[MAXP][5]{};
	std::vector<std::vector<int>> jumps;
	int shotTarget=-1;bool stationaryProbe[MAXP]{};
	int rival[MAXP]{};double nearestOther[MAXP]{},crowdActivity=0;
	std::vector<Trace> flights[H+1];
	std::vector<int> coverCount,border,nav,permanent,walkLatest,jumpLatest;
	std::vector<V> dirs;
	V home, goal, me;
	bool ambush=false;
	int target=-1;
	static void loadTables(){
static bool ready=false; if(ready) return;
{ const char16_t* p = motionNodesData; for(auto& row : motionNodes) row = {short(int(*p++) - 19553),short(int(*p++) - 19553),short(int(*p++) - 19553),short(int(*p++) - 19553)}; }
{ const char16_t* p = motionLeafData; for(auto& row : motionLeaf) for(auto& field:row) field=short(int(*p++)-20355); }
{ const char16_t* p = policyTreeData; for(auto& row : policyTree) row = {short(int(*p++) - 19955),short(int(*p++) - 19955),short(int(*p++) - 19955),short(int(*p++) - 19955)}; }
{ const char16_t* p = policyLeafData; for(auto& row : policyLeaf) for(auto& field:row) field=short(int(*p++)-17632); }
ready=true;
}
	void init(const GameInfo &gi){
loadTables();
		cf=gi.cfg; s=gi.seat; n=gi.n;
		reach=cf.slash_reach; radius=cf.body_r+cf.dart_r;
		i64 slide=cf.kick_v;
		for(int j=0;j<cf.kick_stun;j++){kickTravel+=slide;slide=rdiv(slide*cf.kick_keep,1000);}
		for(int j=0;j<24;j++){double a=6.28318530718*j/24; dirs.push_back({cos(a),sin(a)});}
		for(int k=0;k<n;k++){
			memory[k].x=gi.spx[k];memory[k].y=gi.spy[k];lastSeen[k]=-1;
		}
	}
	int cell(V v,int dt=0) const{
		return cell_of_point(cf,info().M(),std::lround(v.x),std::lround(v.y),t+dt);
	}
	bool los(V a,V b) const{return !wall_between(live,std::lround(a.x),std::lround(a.y),std::lround(b.x),std::lround(b.y));}
	int index(V v) const{
		int x=cell_index(std::lround(v.x)), y=cell_index(std::lround(v.y));
		return live.inside(x,y)?x+y*live.nx:-1;
	}
	// Eight walking neighbors and verified landing pairs across gaps share
	// one distance field. Dash edges cost extra because of the cooldown.
	std::vector<int> refuge;double narrowCore=0;
	std::vector<int> routeFrom(int start,bool allSafe=false) const{
		int w=live.nx;std::vector<int> d(border.size(),-1);
		if(!allSafe && (start<0 || !border[start]))return d;
		std::priority_queue<std::pair<int,int>> heap;
		if(allSafe){
			for(int j=0;j<(int)border.size();j++)if(border[j] && live.w[j]<0){
				d[j]=0;heap.push({0,j});
			}
		}else{d[start]=0;heap.push({0,start});}
		while(!heap.empty()){
			auto a=heap.top();heap.pop();
			int v=a.second,dist=-a.first;if(dist!=d[v])continue;
			auto relax=[&](int id,int cost){
				int nd=dist+cost;if(d[id]<0 || d[id]>nd){d[id]=nd;heap.push({-nd,id});}
			};
			int x=v%w,y=v/w;
			for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
				if((!dx&&!dy)||!live.inside(x+dx,y+dy))continue;
				int id=v+dy*w+dx;
				if(!border[id] || (dy&&dx&&(!border[v+dx] || !border[v+dy*w])))continue;
				relax(id,dx&&dy?14:10);
			}
			for(int j:jumps[v])relax(j,70);
		}
		return d;
	}

	// Reverse the travel times from permanent terrain. A cell may be legal at
	// landing but leave too little time to recharge and cross the gap again.
	std::vector<int> latestDeparture(bool gaps) const{
		int w=live.nx,never=cf.steps+200;
		std::vector<int> latest(border.size(),-10000),falls(border.size(),-10000);
		std::priority_queue<std::pair<int,int>> queue;
		for(int j=0;j<(int)border.size();j++)if(border[j]){
			int f=wave_fall_step(cf,live.w[j]);
			falls[j]=f<0?never:f;
			if(f<0){latest[j]=never;queue.push({never,j});}
		}
		if(queue.empty())return std::vector<int>(border.size(),never);
		while(!queue.empty()){
			auto item=queue.top();queue.pop();
			int v=item.second;if(latest[v]!=item.first)continue;
			auto extend=[&](int u,int duration,int startup){
				int departure=std::min(falls[u]-startup,latest[v]-duration);
				if(departure>latest[u]){latest[u]=departure;queue.push({departure,u});}
			};
			for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
				int x=v%w+dx,y=v/w+dy;if((!dx&&!dy) || !live.inside(x,y))continue;
				int u=y*w+x;
				if(!border[u] || (dx&&dy&&(!border[v+dy*w] || !border[v+dx])))continue;
				int ticks=(int)std::ceil(CELL*(dx&&dy?1.414214:1.)/std::max<i64>(1,cf.run_v));
				extend(u,ticks,1);
			}
			if(gaps)for(int u:jumps[v])extend(u,cf.dash_pre+cf.dash_t+cf.dash_post,cf.dash_pre+1);
		}
		return latest;
	}
	void terrain(){
		int p=t<cf.col_start?-1:int((t-cf.col_start)/cf.col_every);
		if(p==phase)return;
		phase=p;
		live=live_map(cf,info().M(),t);
		int count=live.nx*live.ny;
		border.assign(count,100);
		std::queue<int> q;
		double sx=0,sy=0,num=0;
		for(int j=0;j<count;j++){
			int x=j%live.nx,y=j/live.nx;
			if(live.c[j]==C_PIT||live.c[j]==C_WALL){
				border[j]=0;q.push(j);
			}else{
				if(x==0||y==0||x==live.nx-1||y==live.ny-1){border[j]=1;q.push(j);}
				if(info().M().w[j]<0){sx+=cell_center(x);sy+=cell_center(y);num++;}
			}
		}
		while(!q.empty()){
			int j=q.front();q.pop();
			for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
				int x=j%live.nx+dx,y=j/live.nx+dy;
				if(!live.inside(x,y))continue;
				int u=x+live.nx*y;
				if(border[u]>border[j]+1){border[u]=border[j]+1;q.push(u);}
			}
		}
		home=num?V{sx/num,sy/num}:V{live.width()*.5,live.height()*.5};
		coverCount.assign(count,0);permanent.assign(count,0);
		for(int j=0;j<count;j++)if(border[j]){
			int x=j%live.nx,y=j/live.nx;
			for(int dy=-3;dy<=3;dy++)for(int dx=-3;dx<=3;dx++){
				if(dx*dx+dy*dy>10 || !live.inside(x+dx,y+dy))continue;
				int id=(y+dy)*live.nx+x+dx;
				if(live.w[id]<0 && border[id]>0){
					permanent[j]++;
					if(live.c[id]==C_GRASS)coverCount[j]++;
				}
			}
		}
		jumps.assign(count,{});
		std::vector<char> wallNear(count);
		for(int j=0;j<count;j++)
			wallNear[j]=circle_hits_wall(live,cf.body_r,cell_center(j%live.nx),cell_center(j/live.nx));
		int span=std::lround(double(cf.dash_v*cf.dash_t)/CELL);
		for(int j=0;j<count;j++)if(border[j] && !wallNear[j]){
			int x=j%live.nx,y=j/live.nx;
			for(auto dir:dirs){
				int dx=std::lround(span*dir.x),dy=std::lround(span*dir.y);
				int ex=x+dx,ey=y+dy;
				if(!live.inside(ex,ey))continue;
				int end=ex+ey*live.nx;if(end<=j || !border[end] || wallNear[end])continue;
				bool gap=false,clear=true;
				for(int z=1;z<span*2;z++){
					int ux=x+std::lround(dx*z/(2.*span)),uy=y+std::lround(dy*z/(2.*span));
					int u=ux+uy*live.nx;
					if(wallNear[u] || live.c[u]==C_WALL){clear=false;break;}
					if(live.c[u]==C_PIT)gap=true;
				}
				if(gap&&clear){jumps[j].push_back(end);jumps[end].push_back(j);}
			}
		}
		{
			double mass=0,tight=0;
			for(int j=0;j<count;j++)if(border[j] && live.w[j]<0){
				mass++;tight+=clip((3.6-border[j])/2.4,0.,1.);
			}
			narrowCore=mass?clip((tight/mass-.22)/.50,0.,1.):0;
		}
		refuge=routeFrom(-1,true);walkLatest=latestDeparture(false);
		jumpLatest=latestDeparture(true);
		nav.clear();
	}
	// Concealment requires a continuous path inside grass and outside the
	// delayed viewer's sight radius. On the half-cell lattice, retain its support.
	void trackGrass(int k,int frame,V viewer){
		auto &g=grass[k];if(g.at==frame)return;
		int w=live.nx*2,h=live.ny*2;
		const int step=CELL/2;
		auto center=[&](int j){return V{(j%w+.5)*step,(j/w+.5)*step};};
		auto possible=[&](int j){
			V p=center(j);
			return cell(p,frame-t)==C_GRASS && (p-viewer).len()>cf.see_r-160 &&
				   !circle_hits_wall(live,cf.body_r,std::lround(p.x),std::lround(p.y));
		};
		std::vector<int> next;std::vector<unsigned char> marked(w*h);
		V last=pos(memory[k]);
		if(g.at<0||g.cells.empty()){
			double bound=cf.run_v*std::max(1,frame-lastSeen[k])+270;
			for(int j=0;j<w*h;j++)if((center(j)-last).len()<bound && possible(j))next.push_back(j);
		}else{
			for(int from:g.cells)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
				int x=from%w+dx,y=from/w+dy;if(x<0||y<0||x>=w||y>=h)continue;
				int j=x+y*w;if(marked[j])continue;marked[j]=1;
				if(possible(j))next.push_back(j);
			}
		}
		if(next.empty())for(int j=0;j<w*h;j++)if(possible(j))next.push_back(j);
		g.at=frame;g.cells.swap(next);
		V expected=last+vel(memory[k])*clip(frame-lastSeen[k],0,4);
		double score[3]={1e20,1e20,1e20};for(auto &v:g.point)v=last;
		V lo{1e20,1e20},hi{-1e20,-1e20};
		for(int j:g.cells){
			V p=center(j);double travel=(p-expected).len();
			lo.x=std::min(lo.x,p.x);lo.y=std::min(lo.y,p.y);
			hi.x=std::max(hi.x,p.x);hi.y=std::max(hi.y,p.y);
			double d[3]={travel,.24*travel+(p-viewer).len(),.25*travel+(p-home).len()};
			for(int m=0;m<3;m++)if(d[m]<score[m]){score[m]=d[m];g.point[m]=p;}
		}
		g.span=(hi-lo).len()+step;
	}
	static constexpr int TRAIL=192;
	struct Footstep {V p,v,observer;int frame=-999,state=0,dart=0;};
	Footstep trail[MAXP][TRAIL];
	double trajectoryWeight[MAXP]{};
	// Match several recent steps, not just the current speed. Repeated changes
	// of direction can predict a future turn even while the current velocity
	// still points straight toward the edge.
	struct MotionNode {short feature,threshold,left,right;};
	inline static MotionNode motionNodes[4851] = {};
	inline static constexpr char16_t motionNodesData[] =
u"䱹䵴䱢佛䱰䲕䱣个䱶垍䱤䵅䱲周䱥䳌䱱䳦䱦䲟䱽䱦䱧䲀䱷卵䱨䱷䱱䰵䱩䱰䱤䱥䱪䱭䱱䯌䱫䱬䱠䱡䱡䱡䱠䱡䱢䱡䱢䱤䱮䱯䱠䱡䱣䱡䱠䱡䱤䱡䱪䮮䱱䱴䱣䱡䱲䱳䱠䱡䱥䱡䱠䱡䱦䱡䱥䱡䱵䱶䱠䱡䱧䱡䱠䱡䱨䱡䱳區䱸䱽䱱䰯䱹䱼䱡懕䱺䱻䱠䱡䱩䱡䱠䱡䱪䱡䱠䱡䱫䱡䱷囮䱾䱿䱠䱡䱬䱡䱠䱡䱭䱡䱱䱀䲁䲐䱶凲䲂䲉䱱䯎䲃䲆䱡悟䲄䲅䱠䱡䱮䱡䱠䱡䱯䱡䱱䰎䲇䲈䱠䱡䱰䱡䱠䱡䱱䱡䱿䱦䲊䲍䱪䰠䲋䲌䱠䱡䱲䱡䱠䱡䱳䱡䲂䱦䲎䲏䱠䱡䱴䱡䱠䱡䱵䱡䱥䱡䲑䲘䱯䲴䲒䲕䱦䱡䲓䲔䱠䱡䱶䱡䱠䱡䱷䱡䱡捇䲖䲗䱠䱡䱸䱡䱠䱡䱹䱡䱳垑䲙䲜䱡岖䲚䲛䱠䱡䱺䱡䱠䱡䱻䱡䱻䱢䲝䲞"
u"䱠䱡䱼䱡䱠䱡䱽䱡䱡嬮䲠䲵䱳兓䲡䲬䱶偂䲢䲥䱷侫䲣䲤䱠䱡䱾䱡䱠䱡䱿䱡䱭䲍䲦䲩䱩䱯䲧䲨䱠䱡䲀䱡䱠䱡䲁䱡䱿䱦䲪䲫䱠䱡䲂䱡䱠䱡䲃䱡䱷吜䲭䲲䱪䮟䲮䲯䱠䱡䲄䱡䱶倰䲰䲱䱠䱡䲅䱡䱠䱡䲆䱡䱶励䲳䲴䱠䱡䲇䱡䱠䱡䲈䱡䱦䱡䲶䳅䱡抯䲷䲾䱱䴟䲸䲻䱾䱦䲹䲺䱠䱡䲉䱡䱠䱡䲊䱡䱷亴䲼䲽䱠䱡䲋䱡䱠䱡䲌䱡䱷䙊䲿䳂䱡揭䳀䳁䱠䱡䲍䱡䱠䱡䲎䱡䱱䴑䳃䳄䱠䱡䲏䱡䱠䱡䲐䱡䱷䶘䳆䳉䱦䱢䳇䳈䱠䱡䲑䱡䱠䱡䲒䱡䱡市䳊䳋䱠䱡䲓䱡䱠䱡䲔䱡䱪䱎䳍䴈䲂䱦䳎䳩䱪䮠䳏䳚䱣䱡䳐䳗䱽䱦䳑䳔䲃䱤䳒䳓䱠䱡䲕䱡䱠䱡䲖䱡䲃䱦䳕䳖䱠䱡䲗䱡䱠䱡䲘䱡䱩䱱䳘䳙䱠䱡䲙䱡"
u"䱠䱡䲚䱡䱽䱤䳛䳢䱾䱤䳜䳟䱷且䳝䳞䱠䱡䲛䱡䱠䱡䲜䱡䱱䳬䳠䳡䱠䱡䲝䱡䱠䱡䲞䱡䱭䰥䳣䳦䱱䲗䳤䳥䱠䱡䲟䱡䱠䱡䲠䱡䱱䳗䳧䳨䱠䱡䲡䱡䱠䱡䲢䱡䱡帛䳪䳹䱭䱰䳫䳲䱲撃䳬䳯䱬䯮䳭䳮䱠䱡䲣䱡䱠䱡䲤䱡䱵䯓䳰䳱䱠䱡䲥䱡䱠䱡䲦䱡䱬䬺䳳䳶䱻䱧䳴䳵䱠䱡䲧䱡䱠䱡䲨䱡䱦䱡䳷䳸䱠䱡䲩䱡䱠䱡䲪䱡䱱䲧䳺䴁䱾䱧䳻䳾䱦䱡䳼䳽䱠䱡䲫䱡䱠䱡䲬䱡䱧䱡䳿䴀䱠䱡䲭䱡䱠䱡䲮䱡䱾䱤䴂䴅䱲徛䴃䴄䱠䱡䲯䱡䱠䱡䲰䱡䱨䱧䴆䴇䱠䱡䲱䱡䱠䱡䲲䱡䲂䱦䴉䴨䲃䱦䴊䴙䱽䱦䴋䴒䱣䱦䴌䴏䱷亖䴍䴎䱠䱡䲳䱡䱠䱡䲴䱡䱹䩮䴐䴑䱠䱡䲵䱡䱠䱡䲶䱡䱬䰡䴓䴖䱣䱣䴔䴕䱠䱡䲷䱡"
u"䱠䱡䲸䱡䱦䱡䴗䴘䱠䱡䲹䱡䱠䱡䲺䱡䱿䱥䴚䴡䱨䱢䴛䴞䱤䱡䴜䴝䱠䱡䲻䱡䱠䱡䲼䱡䱦䱡䴟䴠䱠䱡䲽䱡䱠䱡䲾䱡䱭䱡䴢䴥䱷丆䴣䴤䱠䱡䲿䱡䱠䱡䳀䱡䱬䫐䴦䴧䱠䱡䳁䱡䱠䱡䳂䱡䱭䲧䴩䴸䱬䰙䴪䴱䱫䱡䴫䴮䱥䱤䴬䴭䱠䱡䳃䱡䱠䱡䳄䱡䱱䳋䴯䴰䱠䱡䳅䱡䱠䱡䳆䱡䱾䱦䴲䴵䱷䷞䴳䴴䱠䱡䳇䱡䱠䱡䳈䱡䱱䳉䴶䴷䱠䱡䳉䱡䱠䱡䳊䱡䱧䱤䴹䵀䱷伟䴺䴽䱫䳚䴻䴼䱠䱡䳋䱡䱠䱡䳌䱡䱫䳞䴾䴿䱠䱡䳍䱡䱠䱡䳎䱡䱩䱭䵁䵄䱶叆䵂䵃䱠䱡䳏䱡䱠䱡䳐䱡䱠䱡䳑䱡䲂䱦䵆䶯䱸䱡䵇䶆䲃䱧䵈䵧䱾䱧䵉䵘䱷俗䵊䵑䱿䱧䵋䵎䱰䮸䵌䵍䱠䱡䳒䱡䱠䱡䳓䱡䱦䱡䵏䵐䱠䱡䳔䱡䱠䱡䳕䱡"
u"䲂䱤䵒䵕䱳勪䵓䵔䱠䱡䳖䱡䱠䱡䳗䱡䱡撍䵖䵗䱠䱡䳘䱡䱠䱡䳙䱡䱪䱐䵙䵠䱡忕䵚䵝䱼䱧䵛䵜䱠䱡䳚䱡䱠䱡䳛䱡䱱䱰䵞䵟䱠䱡䳜䱡䱠䱡䳝䱡䲁䱥䵡䵤䱲孀䵢䵣䱠䱡䳞䱡䱠䱡䳟䱡䱦䱡䵥䵦䱠䱡䳠䱡䱠䱡䳡䱡䱾䱣䵨䵷䱡愉䵩䵰䱦䱡䵪䵭䱰䰘䵫䵬䱠䱡䳢䱡䱠䱡䳣䱡䱻䱧䵮䵯䱠䱡䳤䱡䱠䱡䳥䱡䱲参䵱䵴䱷䱪䵲䵳䱠䱡䳦䱡䱠䱡䳧䱡䱦䱡䵵䵶䱠䱡䳨䱡䱠䱡䳩䱡䱼䱦䵸䵿䱶嵽䵹䵼䱷亀䵺䵻䱠䱡䳪䱡䱠䱡䳫䱡䱦䱡䵽䵾䱠䱡䳬䱡䱠䱡䳭䱡䱿䱦䶀䶃䱡帴䶁䶂䱠䱡䳮䱡䱠䱡䳯䱡䱲即䶄䶅䱠䱡䳰䱡䱠䱡䳱䱡䱢䱧䶇䶚䱦䱣䶈䶕䲃䱥䶉䶐䱿䱧䶊䶍䱫䱡䶋䶌䱠䱡䳲䱡䱠䱡䳳䱡"
u"䱾䱤䶎䶏䱠䱡䳴䱡䱠䱡䳵䱡䲂䱤䶑䶔䱷䯃䶒䶓䱠䱡䳶䱡䱠䱡䳷䱡䱠䱡䳸䱡䱡怏䶖䶙䱬䲷䶗䶘䱠䱡䳹䱡䱠䱡䳺䱡䱠䱡䳻䱡䱹䥖䶛䶠䱸䷓䶜䶝䱠䱡䳼䱡䱶幁䶞䶟䱠䱡䳽䱡䱠䱡䳾䱡䱸俚䶡䶨䱿䱦䶢䶥䱸侔䶣䶤䱠䱡䳿䱡䱠䱡䴀䱡䱶嶰䶦䶧䱠䱡䴁䱡䱠䱡䴂䱡䱹䲈䶩䶬䱸倯䶪䶫䱠䱡䴃䱡䱠䱡䴄䱡䱿䱤䶭䶮䱠䱡䴅䱡䱠䱡䴆䱡䱡嵦䶰䷫䱪䰤䶱䷎䱽䱦䶲䶿䱭䳏䶳䶺䱦䱡䶴䶷䱧䱣䶵䶶䱠䱡䴇䱡䱠䱡䴈䱡䱦䱢䶸䶹䱠䱡䴉䱡䱠䱡䴊䱡䱬䬖䶻䶼䱠䱡䴋䱡䱳囡䶽䶾䱠䱡䴌䱡䱠䱡䴍䱡䱭䱵䷀䷇䱡小䷁䷄䱾䱦䷂䷃䱠䱡䴎䱡䱠䱡䴏䱡䱱䲱䷅䷆䱠䱡䴐䱡䱠䱡䴑䱡䱿䱤䷈䷋䱩䱣䷉䷊"
u"䱠䱡䴒䱡䱠䱡䴓䱡䱷乆䷌䷍䱠䱡䴔䱡䱠䱡䴕䱡䱭䯷䷏䷜䱧䱤䷐䷗䱫䳝䷑䷔䱱䲓䷒䷓䱠䱡䴖䱡䱠䱡䴗䱡䱬䲯䷕䷖䱠䱡䴘䱡䱠䱡䴙䱡䱱䱼䷘䷙䱠䱡䴚䱡䱷丼䷚䷛䱠䱡䴛䱡䱠䱡䴜䱡䱳倯䷝䷤䱽䱥䷞䷡䱭䴂䷟䷠䱠䱡䴝䱡䱠䱡䴞䱡䱵䧢䷢䷣䱠䱡䴟䱡䱠䱡䴠䱡䱣䱦䷥䷨䱰䰪䷦䷧䱠䱡䴡䱡䱠䱡䴢䱡䲁䱦䷩䷪䱠䱡䴣䱡䱠䱡䴤䱡䱱䲑䷬下䲁䱦䷭䷼䱦䱡䷮䷵䱶宔䷯䷲䱱䰟䷰䷱䱠䱡䴥䱡䱠䱡䴦䱡䱲唼䷳䷴䱠䱡䴧䱡䱠䱡䴨䱡䱼䱥䷶䷹䱲呇䷷䷸䱠䱡䴩䱡䱠䱡䴪䱡䱸䱡䷺䷻䱠䱡䴫䱡䱠䱡䴬䱡䱫䱡䷽丄䱦䱡䷾丁䱱䱐䷿一䱠䱡䴭䱡䱠䱡䴮䱡䱸䱡丂七䱠䱡䴯䱡䱠䱡䴰䱡䱽䱤丅丈"
u"䱮䰵丆万䱠䱡䴱䱡䱠䱡䴲䱡䱦䱡三上䱠䱡䴳䱡䱠䱡䴴䱡䱦䱡丌丛䱺丣不且䲀䱧与丑䱽䱦丏丐䱠䱡䴵䱡䱠䱡䴶䱡䱶変丒专䱠䱡䴷䱡䱠䱡䴸䱡䲃䱢丕丘䱶尮世丗䱠䱡䴹䱡䱠䱡䴺䱡䱫䴜丙业䱠䱡䴻䱡䱠䱡䴼䱡䲁䱦东丣䱶尋丝丠䲃䱦丞丟䱠䱡䴽䱡䱠䱡䴾䱡䱶徾両丢䱠䱡䴿䱡䱠䱡䵀䱡䱡抵两丧䱰䮵严並䱠䱡䵁䱡䱠䱡䵂䱡䱻䱤丨丩䱠䱡䵃䱡䱠䱡䵄䱡䱡枢丫仨䱾䱦丬乽䱶喗中乘䱡崌丮乁䱪䲂丯丸䱡咁丰丳䱡凥丱串䱠䱡䵅䱡䱠䱡䵆䱡䱥䱣临丷䱶䭥丵丶䱠䱡䵇䱡䱠䱡䵈䱡䱠䱡䵉䱡䱶凗丹丼䱢䱧为主䱠䱡䵊䱡䱠䱡䵋䱡䱷䯆丽举䱠䱡䵌䱡䱽䱥丿乀䱠䱡䵍䱡䱠䱡䵎䱡"
u"䱷五乂乏䱿䱤乃么䱿䱣乄久䱠䱡䵏䱡䱷䯷乆乇䱠䱡䵐䱡䱠䱡䵑䱡䱡敍义乌䱵䬬乊之䱠䱡䵒䱡䱠䱡䵓䱡䱡暣乍乎䱠䱡䵔䱡䱠䱡䵕䱡䱤䱧乐乗䲃䱥乑乔䱫䳤乒乓䱠䱡䵖䱡䱠䱡䵗䱡䱽䱧乕乖䱠䱡䵘䱡䱠䱡䵙䱡䱠䱡䵚䱡䱦䱡乙买䱡嵬乚乡䲂䱥乛习䱤䱱乜也䱿䱢九乞䱠䱡䵛䱡䱠䱡䵜䱡䱠䱡䵝䱡䱠䱡䵞䱡䲂䱢乢乩䱱䳡乣书䱯䲺乤乥䱠䱡䵟䱡䱠䱡䵠䱡䱬䰏乧乨䱠䱡䵡䱡䱠䱡䵢䱡䲁䱦乪乭䱾䱤乫乬䱠䱡䵣䱡䱠䱡䵤䱡䱰䲼乮乯䱠䱡䵥䱡䱠䱡䵦䱡䱱䮁乱乲䱠䱡䵧䱡䱷䮪乳乶䱪䳘乴乵䱠䱡䵨䱡䱠䱡䵩䱡䱪䲊乷乺䱹䬲乸乹䱠䱡䵪䱡䱠䱡䵫䱡䱭䳧乻乼䱠䱡䵬䱡䱠䱡䵭䱡"
u"䱿䱦乾亱䱶勘乿亘䱷䩨亀争䲂䱦亁了䱮䳺亂亅䱷䢽亃亄䱠䱡䵮䱡䱠䱡䵯䱡䱠䱡䵰䱡䱶僔亇予䱠䱡䵱䱡䱠䱡䵲䱡䱡愛亊云䱶但事于䱬䲈二亍䱠䱡䵳䱡䱠䱡䵴䱡䱡妚亏亐䱠䱡䵵䱡䱠䱡䵶䱡䱯䲦互井䱪䳆亓五䱠䱡䵷䱡䱠䱡䵸䱡䲀䱦亖亗䱠䱡䵹䱡䱠䱡䵺䱡䲀䱧亙亢䲃䱤亚亟䱸䱡些亞䲁䱦亜亝䱠䱡䵻䱡䱠䱡䵼䱡䱠䱡䵽䱡䱱䳈亠亡䱠䱡䵾䱡䱠䱡䵿䱡䱶呹亣亪䱷䤖交产䲂䱥亥亦䱠䱡䶀䱡䱠䱡䶁䱡䱡悻亨亩䱠䱡䶂䱡䱠䱡䶃䱡䱪䳥享亮䱿䱣京亭䱠䱡䶄䱡䱠䱡䶅䱡䱲䱡亯亰䱠䱡䶆䱡䱠䱡䶇䱡䲂䱦亲仍䱶嘣亳仂䱷伃亴亻䱦䱡亵亸䱱䴉亶亷䱠䱡䶈䱡䱠䱡䶉䱡䱡嗯亹人"
u"䱠䱡䶊䱡䱠䱡䶋䱡䱷僵亼亿䱦䱢亽亾䱠䱡䶌䱡䱠䱡䶍䱡䱡愈什仁䱠䱡䶎䱡䱠䱡䶏䱡䲁䱦仃仈䲁䱥仄仇䲃䱦仅仆䱠䱡䶐䱡䱠䱡䶑䱡䱠䱡䶒䱡䱱䳦仉仌䱢䱡今介䱠䱡䶓䱡䱠䱡䶔䱡䱠䱡䶕䱡䱡己从仙䱷倣仏他䱶半仐仓䱭䳂仑仒䱠䱡䶖䱡䱠䱡䶗䱡䱳䱡仔仕䱠䱡䶘䱡䱠䱡䶙䱡䱬䲐仗付䱠䱡䶚䱡䱠䱡䶛䱡䱱䱼仚仡䱤䱦仛仞䱱䰓仜仝䱠䱡䶜䱡䱠䱡䶝䱡䱡忴仟仠䱠䱡䶞䱡䱠䱡䶟䱡䱦䱡仢以䱶䶆代令䱠䱡䶠䱡䱠䱡䶡䱡䱪䴃仦仧䱠䱡䶢䱡䱠䱡䶣䱡䱡檗仩会䱶嘣仪企䱷䵣仫仼䲂䱤们仵䱷䠰仭仮䱠䱡䶤䱡䲂䱢仯仲䱰䳠仰仱䱠䱡䶥䱡䱠䱡䶦䱡䱷䥦仳仴䱠䱡䶧䱡䱠䱡䶨䱡"
u"䱽䱧件价䱠䱡䶩䱡䱷䨽仸仹䱠䱡䶪䱡䱤䱡仺任䱠䱡䶫䱡䱠䱡䶬䱡䱱䯷份仾䱠䱡䶭䱡䱾䱤仿伀䱠䱡䶮䱡䱠䱡䶯䱡䲀䱧伂伉䱷亴伃伆䲃䱦伄伅䱠䱡䶰䱡䱠䱡䶱䱡䱰䳣伇伈䱠䱡䶲䱡䱠䱡䶳䱡䲂䱤伊休䱬䯻伋伌䱠䱡䶴䱡䲁䱥伍伐䱷䭫伎伏䱠䱡䶵䱡䱠䱡䶶䱡䱠䱡䶷䱡䲂䱧伒众䱽䱧伓伔䱠䱡䶸䱡䱾䱦伕伖䱠䱡䶹䱡䱠䱡䶺䱡䱶圜优伙䱠䱡䶻䱡䱠䱡䶼䱡䱾䱦伛但䲁䱦伜伷䱿䱤伝伪䱾䱥伞伣䱡灕伟伢䲂䱤传伡䱠䱡䶽䱡䱠䱡䶾䱡䱠䱡䶿䱡䱡淇伤伧䲂䱦伥伦䱠䱡䷀䱡䱠䱡䷁䱡䱷䭓伨伩䱠䱡䷂䱡䱠䱡䷃䱡䱷䷳伫伲䱽䱧伬伯䱩䱨伭伮䱠䱡䷄䱡䱠䱡䷅䱡䱭䰪估伱䱠䱡䷆䱡"
u"䱠䱡䷇䱡䱤䱨伳伴䱠䱡䷈䱡䱾䱥伵伶䱠䱡䷉䱡䱠䱡䷊䱡䱶妮伸伿䲂䱣伹伺䱠䱡䷋䱡䱫䲌伻似䱠䱡䷌䱡䱪䵆伽伾䱠䱡䷍䱡䱠䱡䷎䱡䱮䵉佀佁䱠䱡䷏䱡䱭䯇佂佃䱠䱡䷐䱡䱡炷佄佅䱠䱡䷑䱡䱠䱡䷒䱡䱰䵁佇佘䱪䵗佈何䱡潋佉佐䱭䮵佊位䱿䱤佋佌䱠䱡䷓䱡䱠䱡䷔䱡䱹䯠低住䱠䱡䷕䱡䱠䱡䷖䱡䱤䱧佑佒䱠䱡䷗䱡䱶尰体佔䱠䱡䷘䱡䱠䱡䷙䱡䱡湺佖佗䱠䱡䷚䱡䱠䱡䷛䱡䱶尜余佚䱠䱡䷜䱡䱠䱡䷝䱡䱤䱱作俏䱤䱰佝侬䱫䷣佞侕䱵䱡佟侊䱿䱧你佷䱾䱧佡佪䲂䱦佢佧䱤䱧佣佤䱠䱡䷞䱡䱡寁佥佦䱠䱡䷟䱡䱠䱡䷠䱡䱲丿佨佩䱠䱡䷡䱡䱠䱡䷢䱡䱶啫佫佰䱶伷佬佭䱠䱡䷣䱡"
u"䱡屬佮佯䱠䱡䷤䱡䱠䱡䷥䱡䲁䱦佱佴䱯䵑佲佳䱠䱡䷦䱡䱠䱡䷧䱡䱿䱢併佶䱠䱡䷨䱡䱠䱡䷩䱡䱷侳佸侃䱮䶋佹佾䱱䰤佺佻䱠䱡䷪䱡䱾䱦佼佽䱠䱡䷫䱡䱠䱡䷬䱡䲀䱤使侀䱠䱡䷭䱡䱡怶侁侂䱠䱡䷮䱡䱠䱡䷯䱡䱾䱦侄侅䱠䱡䷰䱡䲂䱤來侇䱠䱡䷱䱡䱷冒侈侉䱠䱡䷲䱡䱠䱡䷳䱡䱡屦例侐䱡壺侌侏䱿䱥侍侎䱠䱡䷴䱡䱠䱡䷵䱡䱠䱡䷶䱡䱦䱤侑侔䱸䰋侒侓䱠䱡䷷䱡䱠䱡䷸䱡䱠䱡䷹䱡䱪䱌侖侟䲀䱦侗侚䱳倛侘侙䱠䱡䷺䱡䱠䱡䷻䱡䲂䱤供侜䱠䱡䷼䱡䲁䱧依侞䱠䱡䷽䱡䱠䱡䷾䱡䱡嶕侠侩䱧䱣価侨䱳亹侢侧䲂䱤侣侤䱠䱡䷿䱡䱡孡侥侦䱠䱡一䱡䱠䱡丁䱡䱠䱡丂䱡䱠䱡七䱡"
u"䱷䣯侪侫䱠䱡丄䱡䱠䱡丅䱡䱮䲸侭侸䱰䯓侮侳䱮䬉侯侰䱠䱡丆䱡䱭䱺侱侲䱠䱡万䱡䱠䱡丈䱡䱰䰯侴侷䱳傮侵侶䱠䱡三䱡䱠䱡上䱡䱠䱡下䱡䱷䮤侹係䱡承侺便䱾䱡侻侼䱠䱡丌䱡䱲䱡侽侾䱠䱡不䱡䱠䱡与䱡䱡擝俀俁䱠䱡丏䱡䱠䱡丐䱡䱡慠促俊䱸任俄俉䱽䱢俅俆䱠䱡丑䱡䲀䱦俇俈䱠䱡丒䱡䱠䱡专䱡䱠䱡且䱡䱡暎俋俎䱡斔俌俍䱠䱡丕䱡䱠䱡世䱡䱠䱡丗䱡䱸享俐倍䱸䳯俑俬䱸䮒俒保䱸䨐俓俔䱠䱡丘䱡䱩䱲俕俘䲂䱧俖俗䱠䱡丙䱡䱠䱡业䱡䱡婰俙俜䱯䲨俚俛䱠䱡丛䱡䱠䱡东䱡䱠䱡丝䱡䱤䱲俞信䱸䱊俟俠䱠䱡丞䱡䱠䱡丟䱡䱸䱵俢俧䱽䱥俣俦䱯䳌俤俥䱠䱡丠䱡"
u"䱠䱡両䱡䱠䱡丢䱡䱾䱤俨俩䱠䱡丣䱡䱿䱥俪俫䱠䱡两䱡䱠䱡严䱡䱹俳俭俼䲀䱧修俷䱮䲭俯俴䱿䱥俰俳䱽䱢俱俲䱠䱡並䱡䱠䱡丧䱡䱠䱡丨䱡䱱䴏俵俶䱠䱡丩䱡䱠䱡个䱡䱷伬俸俻䱮䲛俹俺䱠䱡丫䱡䱠䱡丬䱡䱠䱡中䱡䱾䱤俽倄䱷伔俾倁䲂䱢俿倀䱠䱡丮䱡䱠䱡丯䱡䱸䵺倂倃䱠䱡丰䱡䱠䱡丱䱡䱳嘉倅倊䱯䲉倆倇䱠䱡串䱡䱷令倈倉䱠䱡丳䱡䱠䱡临䱡䱮䰐個倌䱠䱡丵䱡䱠䱡丶䱡䱡戾倎倭䱡屰倏倚䱹亴倐倕䱶唴們倒䱠䱡丷䱡䱭䱡倓倔䱠䱡丸䱡䱠䱡丹䱡䲀䱧倖倗䱠䱡为䱡䱷价倘候䱠䱡主䱡䱠䱡丼䱡䱸佡倛倦䱾䱣倜借䲀䱦倝倞䱠䱡丽䱡䱠䱡举䱡䱶峙倠倣䲀䱦倡倢"
u"䱠䱡丿䱡䱠䱡乀䱡䱲哿値倥䱠䱡乁䱡䱠䱡乂䱡䱹乣倧倨䱠䱡乃䱡䱪䱡倩倬䲂䱥倪倫䱠䱡乄䱡䱠䱡久䱡䱠䱡乆䱡䱷佫倮倵䱶嫏倯倴䱿䱦倰倱䱠䱡乇䱡䱭䳾倲倳䱠䱡么䱡䱠䱡义䱡䱠䱡乊䱡䱹仏倶倽䱡某倷倸䱠䱡之䱡䱶塭倹债䱠䱡乌䱡䱶壕倻值䱠䱡乍䱡䱠䱡乎䱡䱠䱡乏䱡䱤䱡倿匰䱱䳖偀况䱪䰇偁僐䲂䱦偂傃䱾䱥偃偠䱰䯽偄偑䱳嗵偅偐䲁䱤偆偋䱦䱡假偊䱭䲣偈偉䱠䱡乐䱡䱠䱡乑䱡䱠䱡乒䱡䱷䡬偌偍䱠䱡乓䱡䱲晋偎偏䱠䱡乔䱡䱠䱡乕䱡䱠䱡乖䱡䱣䱡偒偟䲃䱣偓偘䲂䱢偔偗䲃䱡偕偖䱠䱡乗䱡䱠䱡乘䱡䱠䱡乙䱡䲁䱥偙停䱾䱣做偛䱠䱡乚䱡䱠䱡乛䱡䱱䲖偝偞"
u"䱠䱡乜䱡䱠䱡九䱡䱠䱡乞䱡䱽䱦偡側䱭䱉偢偭䲃䱦偣偨䱧䱤偤偧䱳唀健偦䱠䱡也䱡䱠䱡习䱡䱠䱡乡䱡䱶奊偩偬䱱䱝偪偫䱠䱡乢䱡䱠䱡乣䱡䱠䱡乤䱡䱬䫰偮偯䱠䱡乥䱡䱢䱥偰偳䱰䰧偱偲䱠䱡书䱡䱠䱡乧䱡䱠䱡乨䱡䱱䰯偵偺䱫䲍偶偷䱠䱡乩䱡䱻䱡偸偹䱠䱡乪䱡䱠䱡乫䱡䱲扽偻傀䱷䡥偼偽䱠䱡乬䱡䱫䴒偾偿䱠䱡乭䱡䱠䱡乮䱡䲃䱦傁傂䱠䱡乯䱡䱠䱡买䱡䱳勾傄債䱡庐傅傜䲃䱣傆傏䱦䱡傇傎䱶嗫傈傋䱷乂傉傊䱠䱡乱䱡䱠䱡乲䱡䱽䱥傌傍䱠䱡乳䱡䱠䱡乴䱡䱠䱡乵䱡䱲恠傐傕䱭䵌傑傔䱾䱦傒傓䱠䱡乶䱡䱠䱡乷䱡䱠䱡乸䱡䱶噇傖備䱨䱢傗傘䱠䱡乹䱡䱠䱡乺䱡"
u"䱭䱡傚傛䱠䱡乻䱡䱠䱡乼䱡䱯䱣傝傦䱱䲄傞傥䱱䯼傟傢䱳䧸傠傡䱠䱡乽䱡䱠䱡乾䱡䱮䯺傣傤䱠䱡乿䱡䱠䱡亀䱡䱠䱡亁䱡䱱䲚傧傮䱶媉储傫䱳䰥傩傪䱠䱡亂䱡䱠䱡亃䱡䱲啞催傭䱠䱡亄䱡䱠䱡亅䱡䱺䱡傯傲䱰䰁傰傱䱠䱡了䱡䱠䱡亇䱡䱶哪傳傴䱠䱡予䱡䱠䱡争䱡䱡寋傶僇䱦䱡傷僆䱥䱣傸傿䱡圭傹傼䱷䵪傺傻䱠䱡亊䱡䱠䱡事䱡䲃䱦傽傾䱠䱡二䱡䱠䱡亍䱡䱭䯧僀僃䱬䰤僁僂䱠䱡于䱡䱠䱡亏䱡䱾䱣僄僅䱠䱡亐䱡䱠䱡云䱡䱠䱡互䱡䱽䱦僈働䲃䱣僉僊䱠䱡亓䱡䱯䳔僋僌䱠䱡五䱡䱠䱡井䱡䱾䱦僎像䱠䱡亖䱡䱠䱡亗䱡䱱䱀僑兆䱾䱦僒儋䱰䲅僓僮䲂䱦僔僣䲃䱦僕僜"
u"䱿䱢僖僙䱶夎僗僘䱠䱡亘䱡䱠䱡亙䱡䱦䱡僚僛䱠䱡亚䱡䱠䱡些䱡䱼䱦僝僠䱦䱡僞僟䱠䱡亜䱡䱠䱡亝䱡䲁䱥僡僢䱠䱡亞䱡䱠䱡亟䱡䱿䱣僤僧䱰䰹僥僦䱠䱡亠䱡䱠䱡亡䱡䱫䱡僨僫䲁䱧僩僪䱠䱡亢䱡䱠䱡亣䱡䱥䱡僬僭䱠䱡交䱡䱠䱡亥䱡䱰䳆僯僾䱿䱦僰僷䲂䱦僱僴䱶岨僲僳䱠䱡亦䱡䱠䱡产䱡䱡捴僵僶䱠䱡亨䱡䱠䱡亩䱡䱡搥僸僻䲁䱦價僺䱠䱡亪䱡䱠䱡享䱡䱡晗僼僽䱠䱡京䱡䱠䱡亭䱡䱶吾僿儆䱡斏儀儃䲁䱦儁儂䱠䱡亮䱡䱠䱡亯䱡䲃䱤億儅䱠䱡亰䱡䱠䱡亱䱡䱷侃儇儊䱮䴥儈儉䱠䱡亲䱡䱠䱡亳䱡䱠䱡亴䱡䱣䱤儌儫䲁䱦儍儜䱱䰊儎儕䱬䮎儏儒䱨䱣儐儑䱠䱡亵䱡"
u"䱠䱡亶䱡䱶嘜儓儔䱠䱡亷䱡䱠䱡亸䱡䱶仐儖儙䱷伳儗儘䱠䱡亹䱡䱠䱡人䱡䱶嫐儚儛䱠䱡亻䱡䱠䱡亼䱡䱶僑儝儤䱩䱡儞儡䱫䳝償儠䱠䱡亽䱡䱠䱡亾䱡䱦䱡儢儣䱠䱡亿䱡䱠䱡什䱡䲃䱦儥儨䱮䲁儦儧䱠䱡仁䱡䱠䱡仂䱡䱥䱡儩優䱠䱡仃䱡䱠䱡仄䱡䱿䱢儬儹䱶憯儭儴䲂䱥儮儱䱳仗儯儰䱠䱡仅䱡䱠䱡仆䱡䱰䱦儲儳䱠䱡仇䱡䱠䱡仈䱡䱼䱦儵儶䱠䱡仉䱡䱡憃儷儸䱠䱡今䱡䱠䱡介䱡䲂䱤儺允䲀䱧儻儾䱶悿儼儽䱠䱡仌䱡䱠䱡仍䱡䱬䯤儿兀䱠䱡从䱡䱠䱡仏䱡䱬䪾兂元䱠䱡仐䱡䲀䱦兄充䱠䱡仑䱡䱠䱡仒䱡䱦䱡兇冄䱽䱦先內䲂䱦光兘䲃䱢兊兑䱾䱦克兎䱿䱦兌免䱠䱡仓䱡"
u"䱠䱡仔䱡䱡崉兏児䱠䱡仕䱡䱠䱡他䱡䱾䱣兒兕䱲哌兓兔䱠䱡仗䱡䱠䱡付䱡䱽䱤兖兗䱠䱡仙䱡䱠䱡仚䱡䱡嶌兙兠䱼䱦党兝䱡士兛兜䱠䱡仛䱡䱠䱡仜䱡䱭䲨兞兟䱠䱡仝䱡䱠䱡仞䱡䲁䱦兡兤䱾䱤兢兣䱠䱡仟䱡䱠䱡仠䱡䱻䱡入兦䱠䱡仡䱡䱠䱡仢䱡䱻䱡全具䱰䱡兩兰䱫䱡兪六䱱䱡八公䱠䱡代䱡䱠䱡令䱡䱡娼兮兯䱠䱡以䱡䱠䱡仦䱡䱡摻共兴䱱䱷兲关䱠䱡仧䱡䱠䱡仨䱡䱮䲵兵其䱠䱡仩䱡䱠䱡仪䱡䱾䱦典兽䱾䱣兹兺䱠䱡仫䱡䱶噤养兼䱠䱡们䱡䱠䱡仭䱡䱳䦏兾冁䱨䱡兿冀䱠䱡仮䱡䱠䱡仯䱡䲃䱦冂冃䱠䱡仰䱡䱠䱡仱䱡䱶唁内冖䱷凲円冓䱴䲡冇册䱥䱡冈冉䱠䱡仲䱡"
u"䱿䱣冊冋䱠䱡仳䱡䱠䱡仴䱡䱷䶶再冐䱶勋冎冏䱠䱡仵䱡䱠䱡件䱡䱡愡冑冒䱠䱡价䱡䱠䱡仸䱡䱬䲆冔冕䱠䱡仹䱡䱠䱡仺䱡䱲勤冗冦䱦䱣冘冟䲀䱦写农䲃䱤冚军䱠䱡任䱡䱠䱡仼䱡䱬䳉冝冞䱠䱡份䱡䱠䱡仾䱡䱡拍冠冣䱦䱤冡冢䱠䱡仿䱡䱠䱡伀䱡䱷傮冤冥䱠䱡企䱡䱠䱡伂䱡䲂䱦冧冮䲃䱧冨冫䱷佁冩冪䱠䱡伃䱡䱠䱡伄䱡䱴削冬冭䱠䱡伅䱡䱠䱡伆䱡䲀䱦冯冲䱡扭冰冱䱠䱡伇䱡䱠䱡伈䱡䱵兂决冴䱠䱡伉䱡䱠䱡伊䱡䱥䱡冶剫䱶副冷刖䱱䴚冸凝䱡扩冹凊䱷儙冺凉䲃䱦冻凂䱾䱦冼冿䱷伪冽冾䱠䱡伋䱡䱠䱡伌䱡䱼䱥净凁䱠䱡伍䱡䱠䱡伎䱡䲂䱧凃准䲂䱥凄凅䱠䱡伏䱡"
u"䱠䱡伐䱡䲀䱦凇凈䱠䱡休䱡䱠䱡伒䱡䱠䱡伓䱡䱼䱦凋凔䱷傥凌凓䱡搊凍凐䱷䫖凎减䱠䱡伔䱡䱠䱡伕䱡䱶传凑凒䱠䱡伖䱡䱠䱡众䱡䱠䱡优䱡䱾䱢凕凘䱶儀凖凗䱠䱡伙䱡䱠䱡会䱡䲂䱦凙凜䱿䱦凚凛䱠䱡伛䱡䱠䱡伜䱡䱠䱡伝䱡䱡揧凞函䱡愋凟凮䲃䱦几凧䱾䱦凡凤䱷仫凢凣䱠䱡伞䱡䱠䱡伟䱡䱷䱲凥処䱠䱡传䱡䱠䱡伡䱡䱱䴼凨凫䱷三凩凪䱠䱡伢䱡䱠䱡伣䱡䱬䱜凬凭䱠䱡伤䱡䱠䱡伥䱡䱱䴼凯凶䱯䴫凰凳䱫䴐凱凲䱠䱡伦䱡䱠䱡伧䱡䱶䶬凴凵䱠䱡伨䱡䱠䱡伩䱡䱽䱦凷出䱭䰶凸凹䱠䱡伪䱡䱠䱡伫䱡䱼䱤击凼䱠䱡伬䱡䱠䱡伭䱡䱶亼凾刉䱷䭬凿刄䱶䷊刀刃䱼䱤刁刂"
u"䱠䱡伮䱡䱠䱡伯䱡䱠䱡估䱡䱼䱦刅刈䱭䯥分切䱠䱡伱䱡䱠䱡伲䱡䱠䱡伳䱡䱽䱦刊刏䱡旡刋刎䲂䱣刌刍䱠䱡伴䱡䱠䱡伵䱡䱠䱡伶䱡䱼䱥刐刓䲀䱥刑划䱠䱡伷䱡䱠䱡伸䱡䲁䱤刔刕䱠䱡伹䱡䱠䱡伺䱡䱰䲺列剒䲀䱦刘刳䱱䴋则判䱿䱤刚刟䱶寠创刜䱠䱡伻䱡䱱䳴初刞䱠䱡似䱡䱠䱡伽䱡䱾䱦删刡䱠䱡伾䱡䲃䱦刢刣䱠䱡伿䱡䱠䱡佀䱡䱷䭕別刬䱼䱧刦利䱡择刧刨䱠䱡佁䱡䱠䱡佂䱡䱬䱀刪别䱠䱡佃䱡䱠䱡佄䱡䱷䶵刭到䱡彇刮刯䱠䱡佅䱡䱠䱡但䱡䲁䱦刱刲䱠䱡佇䱡䱠䱡佈䱡䱶婈刴剃䱾䱦刵刼䱡扚制刹䱷佞刷券䱠䱡佉䱡䱠䱡佊䱡䱡旮刺刻䱠䱡佋䱡䱠䱡佌䱡䲁䱤刽剀"
u"䲃䱦刾刿䱠䱡位䱡䱠䱡低䱡䲁䱧剁剂䱠䱡住䱡䱠䱡佐䱡䲂䱢剄剋䱶幁剅剈䱶峚剆則䱠䱡佑䱡䱠䱡佒䱡䱯䳠剉削䱠䱡体䱡䱠䱡佔䱡䲁䱦剌剏䱦䱡前剎䱠䱡何䱡䱠䱡佖䱡䱡悃剐剑䱠䱡佗䱡䱠䱡佘䱡䱡橄剓剨䱡枩剔剟䱿䱢剕剘䱯䳪剖剗䱠䱡余䱡䱠䱡佚䱡䱽䱦剙剜䱽䱤剚剛䱠䱡佛䱡䱠䱡作䱡䲂䱤剝剞䱠䱡佝䱡䱠䱡佞䱡䲁䱧剠剣䱽䱧剡剢䱠䱡佟䱡䱠䱡你䱡䱷䢼剤剥䱠䱡佡䱡䱾䱤剦剧䱠䱡佢䱡䱠䱡佣䱡䲀䱦剩剪䱠䱡佤䱡䱠䱡佥䱡䱡帐剬動䲂䱥剭办䲃䱦剮劉䱳咣副剼䱰䰡剰創䱽䱤剱剴䱾䱦割剳䱠䱡佦䱡䱠䱡佧䱡䱠䱡佨䱡䱾䱥剶剹䱷䯛剷剸䱠䱡佩䱡䱠䱡佪䱡"
u"䱭䱈剺剻䱠䱡佫䱡䱠䱡佬䱡䱷傎剽劄䱰䰈剾劁䱽䱣剿劀䱠䱡佭䱡䱠䱡佮䱡䱾䱥劂劃䱠䱡佯䱡䱠䱡佰䱡䱿䱤劅劈䲂䱢劆劇䱠䱡佱䱡䱠䱡佲䱡䱠䱡佳䱡䱭䰣劊劓䱨䱥劋劒䱲愇劌劏䱡娸劍劎䱠䱡佴䱡䱠䱡併䱡䲀䱤劐劑䱠䱡佶䱡䱠䱡佷䱡䱠䱡佸䱡䱰䰑劔劙䱦䱡劕劘䱯䵐劖劗䱠䱡佹䱡䱠䱡佺䱡䱠䱡佻䱡䱬䬅劚力䱠䱡佼䱡䱾䱧劜劝䱠䱡佽䱡䱠䱡佾䱡䱰䯴功劼䱻䱢加劯䱧䱥务动䱽䱦劢劥䱳妒劣劤䱠䱡使䱡䱠䱡侀䱡䱱䴂劦劧䱠䱡侁䱡䱠䱡侂䱡䱭䯼助劬䲃䱦努劫䱠䱡侃䱡䱠䱡侄䱡䱳唓劭劮䱠䱡侅䱡䱠䱡來䱡䱷䲪劰劵䱴䱡励労䲃䱥劲劳䱠䱡侇䱡䱠䱡侈䱡䱠䱡侉䱡"
u"䱬䱽劶効䱧䱦劷劸䱠䱡侊䱡䱠䱡例䱡䱡姞劺劻䱠䱡侌䱡䱠䱡侍䱡䱭䱡劽勌䱬䭆劾勅䱶咫势勂䱥䱣勀勁䱠䱡侎䱡䱠䱡侏䱡䱭䮕勃勄䱠䱡侐䱡䱠䱡侑䱡䲃䱦勆勉䱬䰆勇勈䱠䱡侒䱡䱠䱡侓䱡䱧䱦勊勋䱠䱡侔䱡䱠䱡侕䱡䱨䱣勍勔䱦䱡勎勑䱯䴵勏勐䱠䱡侖䱡䱠䱡侗䱡䱫䵄勒勓䱠䱡侘䱡䱠䱡侙䱡䱠䱡侚䱡䱾䱦勖勽䱦䱡勗勴䲂䱦勘勧䱿䱦務勠䱷䯆勚勝䲃䱤勛勜䱠䱡供䱡䱠䱡侜䱡䱷䶥勞募䱠䱡依䱡䱠䱡侞䱡䱶婾勡勤䱪䱄勢勣䱠䱡侟䱡䱠䱡侠䱡䱾䱢勥勦䱠䱡価䱡䱠䱡侢䱡䲃䱤勨勯䱶庽勩勬䱲惶勪勫䱠䱡侣䱡䱠䱡侤䱡䱬䱳勭勮䱠䱡侥䱡䱠䱡侦䱡䱨䱤勰勳䱷䲋勱勲"
u"䱠䱡侧䱡䱠䱡侨䱡䱠䱡侩䱡䱥䱥勵勼䲃䱦勶勹䲂䱤勷勸䱠䱡侪䱡䱠䱡侫䱡䲂䱦勺勻䱠䱡侬䱡䱠䱡侭䱡䱠䱡侮䱡䲃䱦勾匛䱶崎勿匌䱥䱢匀匇䱽䱥匁匄䱫䴁匂匃䱠䱡侯䱡䱠䱡侰䱡䱧䱤包匆䱠䱡侱䱡䱠䱡侲䱡䱴䱡匈匋䱲巹匉匊䱠䱡侳䱡䱠䱡侴䱡䱠䱡侵䱡䲂䱦匍匔䱻䱡匎匑䱰䰥匏匐䱠䱡侶䱡䱠䱡侷䱡䱥䱢匒匓䱠䱡侸䱡䱠䱡侹䱡䱰䯿匕匘䱳傯化北䱠䱡侺䱡䱠䱡侻䱡䱦䱡匙匚䱠䱡侼䱡䱠䱡侽䱡䱦䱡匜匩䱿䱦匝匢䱨䱡匞匡䲂䱦匟匠䱠䱡侾䱡䱠䱡便䱡䱠䱡俀䱡䱯䴭匣匦䲁䱦匤匥䱠䱡俁䱡䱠䱡係䱡䱺䱡匧匨䱠䱡促䱡䱠䱡俄䱡䱷䣶匪匫䱠䱡俅䱡䱥䱥匬匯䱧䱤匭匮"
u"䱠䱡俆䱡䱠䱡俇䱡䱠䱡俈䱡䱹䷦匱吸䱡惀匲厹䱹䩮匳単䱣䱥匴千䱱䰢匵區䱡嘵匶匷䱠䱡俉䱡䱾䱧匸匽䱽䱧匹匼䱾䱤区医䱠䱡俊䱡䱠䱡俋䱡䱠䱡俌䱡䱮䱩匾匿䱠䱡俍䱡䱠䱡俎䱡䱤䱨十卂䱠䱡俏䱡䱠䱡俐䱡䱸䴢卄卍䱹䢐卅半䱯䰾卆卉䱸䱋升午䱠䱡俑䱡䱠䱡俒䱡䱠䱡俓䱡䱯䱐卋卌䱠䱡俔䱡䱠䱡俕䱡䱶叉华协䱠䱡俖䱡䱹䤲卐卓䲃䱤卑卒䱠䱡俗䱡䱠䱡俘䱡䱶娖協单䱠䱡俙䱡䱿䱦卖南䱠䱡俚䱡䱠䱡俛䱡䱶埳卙厎䱡啦博危䱢䱨卛卪䱳仨卜卣䱡凧卝占䱭䱡卞卟䱠䱡俜䱡䱠䱡保䱡䱽䱥卡卢䱠䱡俞䱡䱠䱡俟䱡䱷五卤卧䱲塥卥卦䱠䱡俠䱡䱠䱡信䱡䱷克卨卩䱠䱡俢䱡"
u"䱠䱡俣䱡䱪䬪卫印䱨䱤卬卭䱠䱡俤䱡䱶倯卮卯䱠䱡俥䱡䱠䱡俦䱡䱠䱡俧䱡䱷乡卲厁䱪䱙即卺䱽䱦却卷䱣䱤卵卶䱠䱡俨䱡䱠䱡俩䱡䱿䱦卸卹䱠䱡俪䱡䱠䱡俫䱡䱤䱰卻卾䱶仾卼卽䱠䱡俬䱡䱠䱡俭䱡䱹䳡卿厀䱠䱡修䱡䱠䱡俯䱡䱪䱍厂厇䱣䱧厃历䱮䰅厄厅䱠䱡俰䱡䱠䱡俱䱡䱠䱡俲䱡䱳䲆厈压䱣䱤厉厊䱠䱡俳䱡䱠䱡俴䱡䱷冷厌厍䱠䱡俵䱡䱠䱡俶䱡䱽䱣厏厠䱤䱱厐厛䱰䭷厑厔䱯䲊厒厓䱠䱡俷䱡䱠䱡俸䱡䱡埃厕厘䱣䱦厖厗䱠䱡俹䱡䱠䱡俺䱡䱤䱨厙厚䱠䱡俻䱡䱠䱡俼䱡䱹䯶厜厝䱠䱡俽䱡䱹䲞厞原䱠䱡俾䱡䱠䱡俿䱡䱾䱧厡厰䱰䰎厢厩䲃䱥厣厦䱷働厤厥䱠䱡倀䱡"
u"䱠䱡倁䱡䲁䱥厧厨䱠䱡倂䱡䱠䱡倃䱡䱦䱣厪厭䱤䱥厫厬䱠䱡倄䱡䱠䱡倅䱡䱷䷬厮厯䱠䱡倆䱡䱠䱡倇䱡䱤䱯厱厸䱱䱸厲厵䲀䱧厳厴䱠䱡倈䱡䱠䱡倉䱡䱪䲑厶厷䱠䱡倊䱡䱠䱡個䱡䱠䱡倌䱡䱶坕厺叿䱡旷去叜䱷䡄厼叅䱼䱦厽参䱷䛗厾叁䱡挻县叀䱠䱡倍䱡䱠䱡倎䱡䱠䱡倏䱡䱰䲓參叄䱠䱡倐䱡䱠䱡們䱡䱤䱫叆叓䲀䱧叇双䱥䱡又友䱯䴦叉及䱠䱡倒䱡䱠䱡倓䱡䱠䱡倔䱡䱮䲻反叐䱷䷏収叏䱠䱡倕䱡䱠䱡倖䱡䱿䱥发叒䱠䱡倗䱡䱠䱡倘䱡䱿䱦叔叕䱠䱡候䱡䲁䱦取叙䱹䫑受变䱠䱡倚䱡䱠䱡倛䱡䱬䱡叚叛䱠䱡倜䱡䱠䱡倝䱡䱡榄叝叮䲁䱦叞口䱡桓叟叢䱪䳿叠叡䱠䱡倞䱡"
u"䱠䱡借䱡䱠䱡倠䱡䱾䱦古叩䲂䱤句叨䱱䱠另叧䱠䱡倡䱡䱠䱡倢䱡䱠䱡倣䱡䱼䱦只叫䱠䱡値䱡䲂䱤召叭䱠䱡倥䱡䱠䱡倦䱡䱾䱦可司䱷䦦台右䱩䱤叱史䱠䱡倧䱡䱠䱡倨䱡䱭䴭叴号䱪䴬叵叶䱠䱡倩䱡䱠䱡倪䱡䱠䱡倫䱡䱢䱡叹叾䲀䱦叺叻䱠䱡倬䱡䱡樛叼叽䱠䱡倭䱡䱠䱡倮䱡䱠䱡倯䱡䱹䯳吀吏䱤䱰吁各䱰䱮吂吃䱠䱡倰䱡䱠䱡倱䱡䱾䱤吅同䱸佧吆吉䱸仆吇合䱠䱡倲䱡䱠䱡倳䱡䲁䱤吊吋䱠䱡倴䱡䱠䱡倵䱡䱡揜名后䱠䱡倶䱡䱠䱡倷䱡䱡构吐吟䱸䱡向吞䲁䱧吒吙䲂䱤吓吖䱦䱡吔吕䱠䱡倸䱡䱠䱡倹䱡䲂䱧吗吘䱠䱡债䱡䱠䱡倻䱡䱽䱦吚吝䱵䱡君吜䱠䱡值䱡䱠䱡倽䱡"
u"䱠䱡倾䱡䱠䱡倿䱡䱾䱧吠启䱷僺吡吨䲀䱦吢吥䱷䧑吣吤䱠䱡偀䱡䱠䱡偁䱡䱾䱤否吧䱠䱡偂䱡䱠䱡偃䱡䱩䱧吩听䱩䱤吪含䱠䱡偄䱡䱠䱡偅䱡䱯䱊吭吮䱠䱡偆䱡䱠䱡假䱡䱩䱩吰吷䱤䱦吱吴䱱䲖吲吳䱠䱡偈䱡䱠䱡偉䱡䱱䲟吵吶䱠䱡偊䱡䱠䱡偋䱡䱠䱡偌䱡䱣䱤吹呲䱡懨吺呫䱫両吻员䱾䱧吼呉䱿䱧吽呆䲂䱧吾呃䱱䴉吿呀䱠䱡偍䱡䱿䱤呁呂䱠䱡偎䱡䱠䱡偏䱡䱭䰗呄呅䱠䱡偐䱡䱠䱡偑䱡䱹伡呇呈䱠䱡偒䱡䱠䱡偓䱡䱷䳪告呏䱷䦚呋呌䱠䱡偔䱡䱿䱧呍呎䱠䱡偕䱡䱠䱡偖䱡䱡厹呐呑䱠䱡偗䱡䱷仒呒呕䱽䱦呓呔䱠䱡偘䱡䱠䱡偙䱡䱹俪呖呗䱠䱡做䱡䱠䱡偛䱡䱸䯁呙呞"
u"䱼䱧呚呝䱾䱦呛呜䱠䱡停䱡䱠䱡偝䱡䱠䱡偞䱡䱷䠍呟呠䱠䱡偟䱡䱽䱤呡呦䱱䵯呢呣䱠䱡偠䱡䱼䱧呤呥䱠䱡偡䱡䱠䱡偢䱡䱡嶭呧呪䲃䱦周呩䱠䱡偣䱡䱠䱡偤䱡䱠䱡健䱡䱰䱖呬呭䱠䱡偦䱡䱷䦂呮呯䱠䱡偧䱡䱶叁呰呱䱠䱡偨䱡䱠䱡偩䱡䱸亩味咺䱸䵂呴咙䱤䱱呵咄䱮䯪呶命䱰䮻呷呼䱡娈呸呻䱯䷄呹呺䱠䱡偪䱡䱠䱡偫䱡䱠䱡偬䱡䱠䱡偭䱡䱯䳛呾呿䱠䱡偮䱡䱾䱤咀咁䱠䱡偯䱡䱾䱧咂咃䱠䱡偰䱡䱠䱡偱䱡䱹倨咅咎䱤䱲咆咋䱪䪤咇咈䱠䱡偲䱡䱶夁咉咊䱠䱡偳䱡䱠䱡側䱡䱸䫪和咍䱠䱡偵䱡䱠䱡偶䱡䱸䲅咏咔䱫䱡咐咓䱸䱐咑咒䱠䱡偷䱡䱠䱡偸䱡䱠䱡偹䱡䱪䱡咕咘"
u"䱾䱤咖咗䱠䱡偺䱡䱠䱡偻䱡䱠䱡偼䱡䱤䱲咚咧䱤䱱咛咠䱪䴪咜咝䱠䱡偽䱡䱲䱡咞咟䱠䱡偾䱡䱠䱡偿䱡䱹保咡咤䲀䱧咢咣䱠䱡傀䱡䱠䱡傁䱡䲀䱧咥咦䱠䱡傂䱡䱠䱡傃䱡䱸並咨咱䱳喗咩咮䱾䱤咪咭䲀䱤咫咬䱠䱡傄䱡䱠䱡傅䱡䱠䱡傆䱡䱾䱤咯咰䱠䱡傇䱡䱠䱡傈䱡䱷佭咲咷䲀䱤咳咴䱠䱡傉䱡䱶巎咵咶䱠䱡傊䱡䱠䱡傋䱡䲃䱥咸咹䱠䱡傌䱡䱠䱡傍䱡䱤䱲咻哔䱢䱧咼咽䱠䱡傎䱡䱷䮽咾哉䱡愩咿哄䱶屲哀哃䱣䱥品哂䱠䱡傏䱡䱠䱡傐䱡䱠䱡傑䱡䱭䴕哅哆䱠䱡傒䱡䱬䯨哇哈䱠䱡傓䱡䱠䱡傔䱡䱷仌哊哏䱡帩哋哎䲀䱧哌响䱠䱡傕䱡䱠䱡傖䱡䱠䱡傗䱡䱡掜哐哑䱠䱡傘䱡"
u"䱶啃哒哓䱠䱡備䱡䱠䱡傚䱡䱡忼哕哠䱡囪哖哙䱮䲄哗哘䱠䱡傛䱡䱠䱡傜䱡䱹亍哚哛䱠䱡傝䱡䱹作哜哟䱾䱣哝哞䱠䱡傞䱡䱠䱡傟䱡䱠䱡傠䱡䱿䱧員哪䱸伜哢哣䱠䱡傡䱡䱡椐哤哧䱸侖哥哦䱠䱡傢䱡䱠䱡傣䱡䱡樾哨哩䱠䱡傤䱡䱠䱡傥䱡䱸例哫哬䱠䱡傦䱡䱠䱡傧䱡䱹䳦哮垗䱶喩哯噜䱱䳝哰嗁䱪䱕哱啎䱡広哲唛䱢䱥哳唒䱲擄哴唃䱭䰌哵哼䱷倏哶哹䱻䱣哷哸䱠䱡储䱡䱠䱡傩䱡䱬䲓哺哻䱠䱡傪䱡䱠䱡傫䱡䱨䱣哽唀䱦䱡哾哿䱠䱡催䱡䱠䱡傭䱡䲃䱦唁唂䱠䱡傮䱡䱠䱡傯䱡䱭䲍唄唋䲃䱧唅唈䲂䱦唆唇䱠䱡傰䱡䱠䱡傱䱡䱨䱣唉唊䱠䱡傲䱡䱠䱡傳䱡䱨䱣唌唏䱱䱽唍唎"
u"䱠䱡傴䱡䱠䱡債䱡䱬䧀唐唑䱠䱡傶䱡䱠䱡傷䱡䱪䪱唓唖䱩䱳唔唕䱠䱡傸䱡䱠䱡傹䱡䱪䮂唗唚䱣䱪唘唙䱠䱡傺䱡䱠䱡傻䱡䱠䱡傼䱡䱱䱠唜唵䱯䳫唝唪䱲䶰唞唥䱫䲡唟唢䱾䱥唠唡䱠䱡傽䱡䱠䱡傾䱡䱡懫唣唤䱠䱡傿䱡䱠䱡僀䱡䱾䱦唦唧䱠䱡僁䱡䱨䱣唨唩䱠䱡僂䱡䱠䱡僃䱡䱲䱡唫唲䲂䱦唬唯䱼䱤唭售䱠䱡僄䱡䱠䱡僅䱡䱷冊唰唱䱠䱡僆䱡䱠䱡僇䱡䱺䱡唳唴䱠䱡僈䱡䱠䱡僉䱡䱳䮚唶啁䱺䱡唷唼䱷偀唸唻䱧䱥唹唺䱠䱡僊䱡䱠䱡僋䱡䱠䱡僌䱡䲁䱦唽唾䱠䱡働䱡䱶厊唿啀䱠䱡僎䱡䱠䱡像䱡䱲呹啂啉䱱䲛啃商䱯䵒啄啅䱠䱡僐䱡䱠䱡僑䱡䱭䱡啇啈䱠䱡僒䱡䱠䱡僓䱡"
u"䱫䴊啊啋䱠䱡僔䱡䱾䱦啌啍䱠䱡僕䱡䱠䱡僖䱡䱰䲩問喌䱱䱐啐啯䱪䱡啑啠䱶僉啒啙䱢䱥啓啖䱯䱙啔啕䱠䱡僗䱡䱠䱡僘䱡䱷偧啗啘䱠䱡僙䱡䱠䱡僚䱡䱹䩯啚啝䱤䱱啛啜䱠䱡僛䱡䱠䱡僜䱡䲁䱦啞啟䱠䱡僝䱡䱠䱡僞䱡䱱䮿啡啨䲂䱦啢啥䱽䱦啣啤䱠䱡僟䱡䱠䱡僠䱡䱡憺啦啧䱠䱡僡䱡䱠䱡僢䱡䱡慱啩啬䱾䱧啪啫䱠䱡僣䱡䱠䱡僤䱡䱯䲷啭啮䱠䱡僥䱡䱠䱡僦䱡䱥䱡啰啽䱷僊啱啸䱱䲝啲啵䱦䱡啳啴䱠䱡僧䱡䱠䱡僨䱡䱯䴫啶啷䱠䱡僩䱡䱠䱡僪䱡䱦䱡啹啼䱭䱡啺啻䱠䱡僫䱡䱠䱡僬䱡䱠䱡僭䱡䱾䱧啾喅䱷亦啿喂䱽䱣喀喁䱠䱡僮䱡䱠䱡僯䱡䱿䱦喃善䱠䱡僰䱡䱠䱡僱䱡"
u"䲃䱧喆喉䱬䯴喇喈䱠䱡僲䱡䱠䱡僳䱡䱷僟喊喋䱠䱡僴䱡䱠䱡僵䱡䱡攷喍喨䱾䱦喎喛䱡峥喏喖䱪䱡喐喓䱬䱺喑喒䱠䱡僶䱡䱠䱡僷䱡䱪乔喔喕䱠䱡僸䱡䱠䱡價䱡䱦䱡喗喚䱷伵喘喙䱠䱡僺䱡䱠䱡僻䱡䱠䱡僼䱡䱪䳤喜喡䲁䱣喝喞䱠䱡僽䱡䱡庒喟喠䱠䱡僾䱡䱠䱡僿䱡䱭䱢喢喥䱵亡喣喤䱠䱡儀䱡䱠䱡儁䱡䱫䴍喦喧䱠䱡儂䱡䱠䱡儃䱡䱾䱢喩喲䱡枦喪喯䱽䱦喫喬䱠䱡億䱡䱱䱜喭單䱠䱡儅䱡䱠䱡儆䱡䱡桾喰喱䱠䱡儇䱡䱠䱡儈䱡䲂䱤喳喺䱷䰄喴喷䱷䦘喵営䱠䱡儉䱡䱠䱡儊䱡䱷伦喸喹䱠䱡儋䱡䱠䱡儌䱡䱾䱦喻喾䱷偂喼喽䱠䱡儍䱡䱠䱡儎䱡䱡枿喿嗀䱠䱡儏䱡䱠䱡儐䱡"
u"䱲䱡嗂嘍䱿䱦嗃嗨䲂䱤嗄嗗䱡攛嗅嗐䱡座嗆嗉䱷争嗇嗈䱠䱡儑䱡䱠䱡儒䱡䱡拨嗊嗍䱪䱮嗋嗌䱠䱡儓䱡䱠䱡儔䱡䱰䲐嗎嗏䱠䱡儕䱡䱠䱡儖䱡䱷䣷嗑嗖䱶剰嗒嗓䱠䱡儗䱡䱭䳅嗔嗕䱠䱡儘䱡䱠䱡儙䱡䱠䱡儚䱡䱰䲮嗘嗟䱳䱡嗙嗞䱤䱡嗚嗝䱾䱧嗛嗜䱠䱡儛䱡䱠䱡儜䱡䱠䱡儝䱡䱠䱡儞䱡䱶却嗠嗣䱤䱩嗡嗢䱠䱡償䱡䱠䱡儠䱡䱡枂嗤嗧䱿䱣嗥嗦䱠䱡儡䱡䱠䱡儢䱡䱠䱡儣䱡䱡嵘嗩嗰䱳令嗪嗯䱭䳎嗫嗮䲃䱦嗬嗭䱠䱡儤䱡䱠䱡儥䱡䱠䱡儦䱡䱠䱡儧䱡䲃䱦嗱嗾䱤䱤嗲嗹䱡慤嗳嗶䱾䱧嗴嗵䱠䱡儨䱡䱠䱡儩䱡䱾䱦嗷嗸䱠䱡優䱡䱠䱡儫䱡䱰䳚嗺嗽䱷䳺嗻嗼䱠䱡儬䱡䱠䱡儭䱡"
u"䱠䱡儮䱡䱡愴嗿嘆䱷䶐嘀嘃䱱䴚嘁嘂䱠䱡儯䱡䱠䱡儰䱡䱷傘嘄嘅䱠䱡儱䱡䱠䱡儲䱡䱷䖆嘇嘊䱡搆嘈嘉䱠䱡儳䱡䱠䱡儴䱡䱷乮嘋嘌䱠䱡儵䱡䱠䱡儶䱡䱡弤嘎嘿䱷䷩嘏嘪䱲抜嘐嘟䲂䱥嘑嘘䱭䲆嘒嘕䱭䯳嘓嘔䱠䱡儷䱡䱠䱡儸䱡䱽䱤嘖嘗䱠䱡儹䱡䱠䱡儺䱡䱭䲆嘙嘜䱬䯫嘚嘛䱠䱡儻䱡䱠䱡儼䱡䱧䱡嘝嘞䱠䱡儽䱡䱠䱡儾䱡䱶傳嘠嘥䱿䱦嘡嘢䱠䱡儿䱡䱾䱥嘣嘤䱠䱡兀䱡䱠䱡允䱡䱻䱢嘦嘧䱠䱡兂䱡䱳䲴嘨嘩䱠䱡元䱡䱠䱡兄䱡䱰䰧嘫嘴䱭䮩嘬嘭䱠䱡充䱡䱷全嘮嘱䱥䱣嘯嘰䱠䱡兆䱡䱠䱡兇䱡䱦䱡嘲嘳䱠䱡先䱡䱠䱡光䱡䱦䱡嘵嘺䱿䱥嘶嘷䱠䱡兊䱡䱳䲼嘸嘹䱠䱡克䱡"
u"䱠䱡兌䱡䱣䱢嘻嘾䱶划嘼嘽䱠䱡免䱡䱠䱡兎䱡䱠䱡兏䱡䱦䱡噀噕䱾䱦噁噈䱨䱥噂噇䱷䱁噃噄䱠䱡児䱡䲁䱦噅噆䱠䱡兑䱡䱠䱡兒䱡䱠䱡兓䱡䲃䱧噉噎䲃䱤噊噍䱭䰮噋噌䱠䱡兔䱡䱠䱡兕䱡䱠䱡兖䱡䱲廔噏噒䱶倗噐噑䱠䱡兗䱡䱠䱡兘䱡䱳䱪噓噔䱠䱡兙䱡䱠䱡党䱡䱷偦噖噛䱷䧃噗噘䱠䱡兛䱡䱶佘噙噚䱠䱡兜䱡䱠䱡兝䱡䱠䱡兞䱡䱡捫噝圚䱸䱡噞囝䱮䯾噟嚞䲃䱤噠噿䱳丈噡噰䱾䱦噢噩䲂䱥噣噦䱣䱣噤噥䱠䱡兟䱡䱠䱡兠䱡䱡寿噧器䱠䱡兡䱡䱠䱡兢䱡䱲嫍噪噭䱣䱣噫噬䱠䱡兣䱡䱠䱡兤䱡䲃䱣噮噯䱠䱡入䱡䱠䱡兦䱡䱡忇噱噸䲂䱦噲噵䱫䳥噳噴䱠䱡內䱡䱠䱡全䱡"
u"䱡塛噶噷䱠䱡兩䱡䱠䱡兪䱡䱾䱣噹噼䱭䲁噺噻䱠䱡八䱡䱠䱡公䱡䱿䱣噽噾䱠䱡六䱡䱠䱡兮䱡䲂䱥嚀嚏䱾䱦嚁嚈䱾䱣嚂嚅䱵䪽嚃嚄䱠䱡兯䱡䱠䱡兰䱡䱲巗嚆嚇䱠䱡共䱡䱠䱡兲䱡䱭䰠嚉嚌䱭䭹嚊嚋䱠䱡关䱡䱠䱡兴䱡䱱䲷嚍嚎䱠䱡兵䱡䱠䱡其䱡䱭䰂嚐嚗䱡嵬嚑嚔䱴䱡嚒嚓䱠䱡具䱡䱠䱡典䱡䲁䱧嚕嚖䱠䱡兹䱡䱠䱡兺䱡䱷儗嚘嚛䲀䱧嚙嚚䱠䱡养䱡䱠䱡兼䱡䲀䱤嚜嚝䱠䱡兽䱡䱠䱡兾䱡䱦䱡嚟嚾䱱䲅嚠嚯䱱䱝嚡嚨䱬䬓嚢嚥䱭䷜嚣嚤䱠䱡兿䱡䱠䱡冀䱡䱢䱥嚦嚧䱠䱡冁䱡䱠䱡冂䱡䲃䱣嚩嚬䲂䱦嚪嚫䱠䱡冃䱡䱠䱡冄䱡䱾䱣嚭嚮䱠䱡内䱡䱠䱡円䱡䱡姸嚰嚷䱭䳎嚱嚴"
u"䱭䰈嚲嚳䱠䱡冇䱡䱠䱡冈䱡䱨䱢嚵嚶䱠䱡冉䱡䱠䱡冊䱡䱾䱦嚸嚻䲂䱥嚹嚺䱠䱡冋䱡䱠䱡册䱡䱽䱥嚼嚽䱠䱡再䱡䱠䱡冎䱡䱽䱣嚿囎䱿䱦囀囇䱾䱧囁囄䱤䱨囂囃䱠䱡冏䱡䱠䱡冐䱡䱦䱢囅囆䱠䱡冑䱡䱠䱡冒䱡䱦䱢囈囋䱫䳓囉囊䱠䱡冓䱡䱠䱡冔䱡䱥䱤囌囍䱠䱡冕䱡䱠䱡冖䱡䲁䱦囏囖䱵举囐囓䱦䱣囑囒䱠䱡冗䱡䱠䱡冘䱡䱩䱬囔囕䱠䱡写䱡䱠䱡冚䱡䲃䱧囗囚䱢䱥囘囙䱠䱡军䱡䱠䱡农䱡䲀䱧四囜䱠䱡冝䱡䱠䱡冞䱡䱣䱥回囿䱦䱣囟囸䱯䲹因园䱪䱖囡囦䱸倒团団䱠䱡冟䱡䱱䲦囤囥䱠䱡冠䱡䱠䱡冡䱡䱯䮪囧囪䱰䲴囨囩䱠䱡冢䱡䱠䱡冣䱡䱹䰳囫囬䱠䱡冤䱡䱠䱡冥䱡"
u"䲀䱧囮図䱱䳜囯困䱠䱡冦䱡䱿䱦囱囲䱠䱡冧䱡䱠䱡冨䱡䲁䱦围囷䱥䱡囵囶䱠䱡冩䱡䱠䱡冪䱡䱠䱡冫䱡䱫䲒囹囼䱤䱣固囻䱠䱡冬䱡䱠䱡冭䱡䱬䲎国图䱠䱡冮䱡䱠䱡冯䱡䱸侙圀圏䱸丮圁圄䱯䱀圂圃䱠䱡冰䱡䱠䱡冱䱡䱶崬圅圊䱱䱮圆圉䱹䦊圇圈䱠䱡冲䱡䱠䱡决䱡䱠䱡冴䱡䲀䱧國圌䱠䱡况䱡䱹䥨圍圎䱠䱡冶䱡䱠䱡冷䱡䱸倀圐圓䱿䱦圑園䱠䱡冸䱡䱠䱡冹䱡䱣䱦圔圕䱠䱡冺䱡䱹䱣圖圙䱤䱳圗團䱠䱡冻䱡䱠䱡冼䱡䱠䱡冽䱡䱡櫄圛坨䱲噚圜均䱾䱤圝圮䱸䱡圞圭䱬䱃土圦䱬䯳圠圣䱡术圡圢䱠䱡冾䱡䱠䱡冿䱡䲁䱣圤圥䱠䱡净䱡䱠䱡凁䱡䱡枑圧圪䱴䦞在圩䱠䱡凂䱡"
u"䱠䱡凃䱡䱷䨕圫圬䱠䱡凄䱡䱠䱡凅䱡䱠䱡准䱡䱷仗圯圾䱡椑地圷䱰䳥圱圴䱾䱦圲圳䱠䱡凇䱡䱠䱡凈䱡䲂䱦圵圶䱠䱡凉䱡䱠䱡凊䱡䲀䱦圸圻䱿䱥圹场䱠䱡凋䱡䱠䱡凌䱡䱶噂圼圽䱠䱡凍䱡䱠䱡凎䱡䲀䱧圿坄䱣䱡址坃䱰䳁坁坂䱠䱡减䱡䱠䱡凐䱡䱠䱡凑䱡䱦䱡坅坆䱠䱡凒䱡䱠䱡凓䱡䱦䱡坈块䱳䩽坉坌䱶愷坊坋䱠䱡凔䱡䱠䱡凕䱡䲀䱦坍坒䲁䱦坎坏䱠䱡凖䱡䲂䱤坐坑䱠䱡凗䱡䱠䱡凘䱡䱣䱦坓坖䱩䱪坔坕䱠䱡凙䱡䱠䱡凚䱡䱠䱡凛䱡䲁䱥坘坝䱯䲚坙坜䱼䱦坚坛䱠䱡凜䱡䱠䱡凝䱡䱠䱡凞䱡䲂䱧坞坣䲁䱧坟坠䱠䱡凟䱡䱰䱔坡坢䱠䱡几䱡䱠䱡凡䱡䱲昳坤坧䱷䲨坥坦"
u"䱠䱡凢䱡䱠䱡凣䱡䱠䱡凤䱡䱷佖坩垊䱽䱧坪坯䱩䱧坫坬䱠䱡凥䱡䱷䫷坭坮䱠䱡処䱡䱠䱡凧䱡䱾䱦坰坿䱾䱥坱坸䱫䱦坲坵䱮䵎坳坴䱠䱡凨䱡䱠䱡凩䱡䱶姂坶坷䱠䱡凪䱡䱠䱡凫䱡䱱䲭坹坼䲁䱦坺坻䱠䱡凬䱡䱠䱡凭䱡䱷䫂坽坾䱠䱡凮䱡䱠䱡凯䱡䱰䴽垀垇䱭䰛垁垄䱩䱦垂垃䱠䱡凰䱡䱠䱡凱䱡䱱䱕垅垆䱠䱡凲䱡䱠䱡凳䱡䱡瀜垈垉䱠䱡凴䱡䱠䱡凵䱡䱰䳓型垐䱩䱣垌垏䱯䲃垍垎䱠䱡凶䱡䱠䱡凷䱡䱠䱡凸䱡䱼䱧垑垖䱩䱧垒垓䱠䱡凹䱡䱬䭻垔垕䱠䱡出䱡䱠䱡击䱡䱠䱡凼䱡䱣䱦垘堹䱪䲽垙埰䱤䱰垚埛䱷倄垛埈䱿䱥垜垳䱾䱧垝垦䲂䱣垞垡䲁䱧垟垠䱠䱡函䱡䱠䱡凾䱡"
u"䱿䱤垢垥䱿䱣垣垤䱠䱡凿䱡䱠䱡刀䱡䱠䱡刁䱡䱶剄垧垬䱡幈垨垫䱶侩垩垪䱠䱡刂䱡䱠䱡刃䱡䱠䱡刄䱡䲁䱦垭垰䱥䱣垮垯䱠䱡刅䱡䱠䱡分䱡䱥䱣垱垲䱠䱡切䱡䱠䱡刈䱡䱵䱡垴埃䱢䱥垵垼䱤䱡垶垹䱱䲗垷垸䱠䱡刉䱡䱠䱡刊䱡䲃䱧垺垻䱠䱡刋䱡䱠䱡刌䱡䱶妥垽埀䱫䷵垾垿䱠䱡刍䱡䱠䱡刎䱡䲁䱧埁埂䱠䱡刏䱡䱠䱡刐䱡䱦䱣埄埅䱠䱡刑䱡䱡彅埆埇䱠䱡划䱡䱠䱡刓䱡䱵䱡埉埘䱤䱯埊埕䱾䱧埋埐䲂䱧埌埏䱱䴡埍城䱠䱡刔䱡䱠䱡刕䱡䱠䱡刖䱡䱮䪒埑埒䱠䱡列䱡䱱䰔埓埔䱠䱡刘䱡䱠䱡则䱡䱨䱡埖埗䱠䱡刚䱡䱠䱡创䱡䱡巬埙埚䱠䱡刜䱡䱠䱡初䱡䱪䮀埜埥䱹佥埝埠"
u"䱮䬾埞域䱠䱡刞䱡䱠䱡刟䱡䱤䱱埡埤䱼䱦埢埣䱠䱡删䱡䱠䱡刡䱡䱠䱡刢䱡䱤䱱埦埫䱽䱢埧埨䱠䱡刣䱡䱯之埩埪䱠䱡判䱡䱠䱡別䱡䱽䱣埬埭䱠䱡刦䱡䱸䰯埮埯䱠䱡刧䱡䱠䱡刨䱡䱤䱰埱堊䱡弛埲堅䱫䵲埳基䱷䭬埴執䱿䱧埵埶䱠䱡利䱡䱠䱡刪䱡䱶僨埸培䱠䱡别䱡䱠䱡刬䱡䱶宨埻堄䱾䱦埼堁䱼䱥埽埾䱠䱡刭䱡䱾䱤埿堀䱠䱡刮䱡䱠䱡刯䱡䱽䱤堂堃䱠䱡到䱡䱠䱡刱䱡䱠䱡刲䱡䱷䨽堆堇䱠䱡刳䱡䱡昡堈堉䱠䱡刴䱡䱠䱡刵䱡䱫乜堋堢䱼䱧堌堑䱡排堍堐䱤䱱堎堏䱠䱡制䱡䱠䱡刷䱡䱠䱡券䱡䱡撞堒堛䱫䷝堓堘䱴䪴堔堗䱡婮堕堖䱠䱡刹䱡䱠䱡刺䱡䱠䱡刻䱡䱤䱱堙堚"
u"䱠䱡刼䱡䱠䱡刽䱡䱷䰻堜堡䱡梀堝堠䱷䧷堞堟䱠䱡刾䱡䱠䱡刿䱡䱠䱡剀䱡䱠䱡剁䱡䱷乂堣堰䱤䱱堤堫䱲亇堥堨䱪䶿堦堧䱠䱡剂䱡䱠䱡剃䱡䱼䱧堩堪䱠䱡剄䱡䱠䱡剅䱡䲀䱧堬堯䱫仱堭堮䱠䱡剆䱡䱠䱡則䱡䱠䱡剈䱡䱡懨報堶䱩䱱堲堳䱠䱡剉䱡䱹俬場堵䱠䱡削䱡䱠䱡剋䱡䱡暡堷堸䱠䱡剌䱡䱠䱡前䱡䱸乲堺塟䱸䱣堻塊䱵䱡堼塉䱸䫳堽塀䱹佣堾堿䱠䱡剎䱡䱠䱡剏䱡䱹倾塁塄䱸䮍塂塃䱠䱡剐䱡䱠䱡剑䱡䱾䱤塅塆䱠䱡剒䱡䱶嘀塇塈䱠䱡剓䱡䱠䱡剔䱡䱠䱡剕䱡䱹倪塋塘䲀䱧塌塓䱹俳塍塐䲁䱦塎塏䱠䱡剖䱡䱠䱡剗䱡䱨䱡塑塒䱠䱡剘䱡䱠䱡剙䱡䱷䷭塔塕䱠䱡剚䱡"
u"䱣䱧塖塗䱠䱡剛䱡䱠䱡剜䱡䱸䳑塙塜䱱䲿塚塛䱠䱡剝䱡䱠䱡剞䱡䱶墶塝塞䱠䱡剟䱡䱠䱡剠䱡䱸俏塠境䱡揁塡塺䱡塒塢塥䱹任塣塤䱠䱡剡䱡䱠䱡剢䱡䱹会塦塯䱹仇塧塪䲃䱢塨塩䱠䱡剣䱡䱠䱡剤䱡䲀䱤填塬䱠䱡剥䱡䲀䱦塭塮䱠䱡剦䱡䱠䱡剧䱡䱸付塰塵䲀䱦塱塴䱼䱧塲塳䱠䱡剨䱡䱠䱡剩䱡䱠䱡剪䱡䲀䱦塶塹䱼䱧塷塸䱠䱡剫䱡䱠䱡剬䱡䱠䱡剭䱡䱷何塻塼䱠䱡剮䱡䱡梊塽塾䱠䱡副䱡䱯䲰塿墂䱸佾墀墁䱠䱡剰䱡䱠䱡剱䱡䱠䱡割䱡䱡尤墄墉䱶哘墅墆䱠䱡剳䱡䱱䱭墇墈䱠䱡剴䱡䱠䱡創䱡䱡橲墊墏䱼䱧墋墌䱠䱡剶䱡䱷䴫墍墎䱠䱡剷䱡䱠䱡剸䱡䱠䱡剹䱡䱹乁墑嬺"
u"䱰䲇墒娙䱶堉墓奲䱱䳷墔夏䱰䱑墕壐䱪䱜墖墳䱾䱦増墦䱡峥墘墟䲂䱤墙墜䱪䮷墚墛䱠䱡剺䱡䱠䱡剻䱡䱦䱡墝增䱠䱡剼䱡䱠䱡剽䱡䱱䲓墠墣䱡懽墡墢䱠䱡剾䱡䱠䱡剿䱡䱲圜墤墥䱠䱡劀䱡䱠䱡劁䱡䱨䱤墧墮䱱䱆墨墫䱲塓墩墪䱠䱡劂䱡䱠䱡劃䱡䱲嚘墬墭䱠䱡劄䱡䱠䱡劅䱡䱪䬭墯墰䱠䱡劆䱡䱭䲪墱墲䱠䱡劇䱡䱠䱡劈䱡䱢䱥墴壃䱷偖墵墼䱥䱡墶墹䱱䱲墷墸䱠䱡劉䱡䱠䱡劊䱡䱾䱥墺墻䱠䱡劋䱡䱠䱡劌䱡䱥䱢墽壀䱱䮼墾墿䱠䱡劍䱡䱠䱡劎䱡䱡堁壁壂䱠䱡劏䱡䱠䱡劐䱡䱹䯡壄壉䱩䱲壅壆䱠䱡劑䱡䱸䴛壇壈䱠䱡劒䱡䱠䱡劓䱡䱭䱡壊壍䱿䱥壋壌䱠䱡劔䱡䱠䱡劕䱡"
u"䱧䱤壎壏䱠䱡劖䱡䱠䱡劗䱡䱱䱅壑声䲂䱦壒壡䱫䱡壓壚䱽䱤壔壗䱤䱪壕壖䱠䱡劘䱡䱠䱡劙䱡䱷勌壘壙䱠䱡劚䱡䱠䱡力䱡䱷䯥壛壞䱿䱥壜壝䱠䱡劜䱡䱠䱡劝䱡䱿䱦壟壠䱠䱡办䱡䱠䱡功䱡䱾䱤壢壩䱶嗕壣壦䱶劋壤壥䱠䱡加䱡䱠䱡务䱡䱢䱥壧壨䱠䱡劢䱡䱠䱡劣䱡䱱䯪壪壭䱩䱧士壬䱠䱡劤䱡䱠䱡劥䱡䱲䱡壮壯䱠䱡劦䱡䱠䱡劧䱡䱩䱧壱夀䱯䳝売壹䱷偗壳壶䱡岱壴壵䱠䱡动䱡䱠䱡助䱡䱭䲯壷壸䱠䱡努䱡䱠䱡劫䱡䱥䱢壺壽䱷倫壻壼䱠䱡劬䱡䱠䱡劭䱡䱨䱡壾壿䱠䱡劮䱡䱠䱡劯䱡䱦䱡夁夈䱾䱦夂夅䲂䱣夃处䱠䱡劰䱡䱠䱡励䱡䲃䱦夆备䱠䱡劲䱡䱠䱡劳䱡䱡得変夌"
u"䱡吖夊夋䱠䱡労䱡䱠䱡劵䱡䱺䱡复夎䱠䱡劶䱡䱠䱡劷䱡䱥䱡夐夳䱦䱡夑央䱡扼夒够䱷䷋夓多䱿䱦夔夗䱷䫉夕外䱠䱡劸䱡䱠䱡効䱡䲃䱦夘夙䱠䱡劺䱡䱠䱡劻䱡䱷兎夛夞䱩䱡夜夝䱠䱡劼䱡䱠䱡劽䱡䱠䱡劾䱡䱶仓夠大䱷䲀夡夤䲃䱦夢夣䱠䱡势䱡䱠䱡勀䱡䱷也夥夦䱠䱡勁䱡䱠䱡勂䱡䱡搡夨夫䱽䱦天太䱠䱡勃䱡䱠䱡勄䱡䱷䜽夬夭䱠䱡勅䱡䱠䱡勆䱡䱷伋夯夲䱷䦈夰失䱠䱡勇䱡䱠䱡勈䱡䱠䱡勉䱡䲃䱧头奓䱽䱦夵奄䲂䱥夶夽䱾䱥夷夺䱷䰢夸夹䱠䱡勊䱡䱠䱡勋䱡䱬䰃夻夼䱠䱡勌䱡䱠䱡勍䱡䱡彂夾奁䱴䱡夿奀䱠䱡勎䱡䱠䱡勏䱡䱳䣡奂奃䱠䱡勐䱡䱠䱡勑䱡䱡幔奅奌"
u"䲀䱦奆奉䱦䱡奇奈䱠䱡勒䱡䱠䱡勓䱡䱪䯛奊奋䱠䱡勔䱡䱠䱡動䱡䱾䱦奍奐䱲尌奎奏䱠䱡勖䱡䱠䱡勗䱡䱧䱥契奒䱠䱡勘䱡䱠䱡務䱡䱡巌奔奣䱶全奕奜䱲垏奖奙䱳僟套奘䱠䱡勚䱡䱠䱡勛䱡䱨䱦奚奛䱠䱡勜䱡䱠䱡勝䱡䱨䱤奝奠䱦䱡奞奟䱠䱡勞䱡䱠䱡募䱡䱭䭮奡奢䱠䱡勠䱡䱠䱡勡䱡䱯䴨奤奫䱾䱤奥奨䱮䱄奦奧䱠䱡勢䱡䱠䱡勣䱡䱿䱦奩奪䱠䱡勤䱡䱠䱡勥䱡䱲弲奬奯䱦䱡奭奮䱠䱡勦䱡䱠䱡勧䱡䱭䱡奰奱䱠䱡勨䱡䱠䱡勩䱡䱸䱡女姠䱰䰆奴妳䱳仲奵妔䱾䱦奶妅䲂䱢奷奾䱦䱡奸奻䱾䱣她奺䱠䱡勪䱡䱠䱡勫䱡䱢䱥奼好䱠䱡勬䱡䱠䱡勭䱡䱲射奿如䲁䱧妀妁䱠䱡勮䱡"
u"䱠䱡勯䱡䲂䱤妃妄䱠䱡勰䱡䱠䱡勱䱡䲃䱣妆妍䱦䱡妇妊䱲怞妈妉䱠䱡勲䱡䱠䱡勳䱡䱩䱫妋妌䱠䱡勴䱡䱠䱡勵䱡䲁䱦妎妑䱨䱡妏妐䱠䱡勶䱡䱠䱡勷䱡䱱䳨妒妓䱠䱡勸䱡䱠䱡勹䱡䱡巶妕妤䲂䱦妖妝䱫䳆妗妚䱭䯳妘妙䱠䱡勺䱡䱠䱡勻䱡䲃䱤妛妜䱠䱡勼䱡䱠䱡勽䱡䱬䲗妞妡䱲峜妟妠䱠䱡勾䱡䱠䱡勿䱡䱽䱦妢妣䱠䱡匀䱡䱠䱡匁䱡䱾䱦妥妬䱿䱤妦妩䱲幥妧妨䱠䱡匂䱡䱠䱡匃䱡䱵䯾妪妫䱠䱡匄䱡䱠䱡包䱡䲁䱦妭妰䱱䲺妮妯䱠䱡匆䱡䱠䱡匇䱡䲃䱦妱妲䱠䱡匈䱡䱠䱡匉䱡䱡昔妴姓䱱䲯妵姄䱦䱡妶妽䱪䱁妷妺䱾䱦妸妹䱠䱡匊䱡䱠䱡匋䱡䱱䱔妻妼䱠䱡匌䱡䱠䱡匍䱡"
u"䲂䱦妾姁䱲彠妿姀䱠䱡匎䱡䱠䱡匏䱡䲁䱦姂姃䱠䱡匐䱡䱠䱡匑䱡䱦䱡姅姌䱡姪姆姉䱭䯍姇姈䱠䱡匒䱡䱠䱡匓䱡䱾䱢姊始䱠䱡匔䱡䱠䱡匕䱡䱦䱢姍姐䱲帵姎姏䱠䱡化䱡䱠䱡北䱡䱾䱧姑姒䱠䱡匘䱡䱠䱡匙䱡䱷傓委姙䱷䧮姕姖䱠䱡匚䱡䱲䱡姗姘䱠䱡匛䱡䱠䱡匜䱡䱩䱤姚姟䱷军姛姜䱠䱡匝䱡䱡橖姝姞䱠䱡匞䱡䱠䱡匟䱡䱠䱡匠䱡䱸侵姡姴䱩䱲姢姣䱠䱡匡䱡䱸令姤姭䱸䶭姥姦䱠䱡匢䱡䱶嵼姧姪䲁䱧姨姩䱠䱡匣䱡䱠䱡匤䱡䲂䱢姫姬䱠䱡匥䱡䱠䱡匦䱡䲂䱤姮姳䱡庮姯姰䱠䱡匧䱡䱿䱦姱姲䱠䱡匨䱡䱠䱡匩䱡䱠䱡匪䱡䱤䱰姵娎䱱䲐姶娃䱦䱡姷姾䱿䱥姸姻䱱䰍姹姺"
u"䱠䱡匫䱡䱠䱡匬䱡䲂䱥姼姽䱠䱡匭䱡䱠䱡匮䱡䱰䱏姿娀䱠䱡匯䱡䱡恸威娂䱠䱡匰䱡䱠䱡匱䱡䱦䱡娄娋䱾䱦娅娈䱶嵟娆娇䱠䱡匲䱡䱠䱡匳䱡䲃䱤娉娊䱠䱡匴䱡䱠䱡匵䱡䲀䱧娌娍䱠䱡匶䱡䱠䱡匷䱡䱹䲓娏娒䱡州娐娑䱠䱡匸䱡䱠䱡匹䱡䱡昮娓娘䱸倶娔娗䱹䷒娕娖䱠䱡区䱡䱠䱡医䱡䱠䱡匼䱡䱠䱡匽䱡䱶傓娚媍䲂䱦娛婐䱷丑娜娿䱡彖娝娪䱵䣯娞娡䱪䱡娟娠䱠䱡匾䱡䱠䱡匿䱡䱭䲎娢娧䱧䱨娣娦䱷䬚娤娥䱠䱡區䱡䱠䱡十䱡䱠䱡卂䱡䱱䴊娨娩䱠䱡千䱡䱠䱡卄䱡䱱䴓娫娸䲂䱤娬娳䱱䲱娭娰䱰䳅娮娯䱠䱡卅䱡䱠䱡卆䱡䲀䱦娱娲䱠䱡升䱡䱠䱡午䱡䱫䵎娴娷䱷䴮娵娶"
u"䱠䱡卉䱡䱠䱡半䱡䱠䱡卋䱡䱤䱥娹娾䱶䷻娺娻䱠䱡卌䱡䱼䱦娼娽䱠䱡卍䱡䱠䱡华䱡䱠䱡协䱡䱷儢婀婋䱡幟婁婂䱠䱡卐䱡䱥䱡婃婊䱱䳂婄婇䱫䴸婅婆䱠䱡卑䱡䱠䱡卒䱡䱱䴥婈婉䱠䱡卓䱡䱠䱡協䱡䱠䱡单䱡䱡愊婌婏䱡尋婍婎䱠䱡卖䱡䱠䱡南䱡䱠䱡単䱡䱡峪婑婠䱪䷉婒婟䱭䳎婓婜䱬䰰婔婕䱠䱡卙䱡䱡唧婖婙䱸䳶婗婘䱠䱡博䱡䱠䱡卛䱡䲃䱣婚婛䱠䱡卜䱡䱠䱡卝䱡䱷佢婝婞䱠䱡卞䱡䱠䱡卟䱡䱠䱡占䱡䱱䱎婡婴䱤䱨婢婭䱱䰀婣婨䱡恊婤婥䱠䱡卡䱡䲀䱦婦婧䱠䱡卢䱡䱠䱡卣䱡䱮䳘婩婬䱩䱨婪婫䱠䱡卤䱡䱠䱡卥䱡䱠䱡卦䱡䱡態婮婳䱡帍婯婰䱠䱡卧䱡䱡彍婱婲"
u"䱠䱡卨䱡䱠䱡卩䱡䱠䱡卪䱡䱯䴆婵媀䱯䳝婶婻䱵䱡婷婺䱤䱨婸婹䱠䱡卫䱡䱠䱡卬䱡䱠䱡卭䱡䱩䱩婼婽䱠䱡卮䱡䱡愮婾婿䱠䱡卯䱡䱠䱡印䱡䱱䲔媁媆䱱䱭媂媃䱠䱡危䱡䱰䳀媄媅䱠䱡卲䱡䱠䱡即䱡䱱䳒媇媊䱡恑媈媉䱠䱡却䱡䱠䱡卵䱡䱩䱦媋媌䱠䱡卶䱡䱠䱡卷䱡䱡晉媎嫳䱾䱦媏媸䱤䱯媐媭䱿䱦媑媞䱬䰌媒媗䱧䱤媓媖䱳䱡媔媕䱠䱡卸䱡䱠䱡卹䱡䱠䱡卺䱡䱤䱧媘媛䱷亦媙媚䱠䱡卻䱡䱠䱡卼䱡䱡巸媜媝䱠䱡卽䱡䱠䱡卾䱡䱦䱡媟媦䱾䱢媠媣䱲䱡媡媢䱠䱡卿䱡䱠䱡厀䱡䱾䱤媤媥䱠䱡厁䱡䱠䱡厂䱡䱤䱧媧媪䱷乍媨媩䱠䱡厃䱡䱠䱡厄䱡䱱䯈媫媬䱠䱡厅䱡䱠䱡历䱡"
u"䱤䱲媮媳䱤䱱媯媲䱤䱰媰媱䱠䱡厇䱡䱠䱡厈䱡䱠䱡厉䱡䱹䱱媴媷䱸候媵媶䱠䱡厊䱡䱠䱡压䱡䱠䱡厌䱡䲀䱧媹嫔䱱䲮媺嫇䱤䱡媻嫂䱫䲲媼媿䲃䱣媽媾䱠䱡厍䱡䱠䱡厎䱡䱽䱢嫀嫁䱠䱡厏䱡䱠䱡厐䱡䱤䱰嫃嫆䱼䱧嫄嫅䱠䱡厑䱡䱠䱡厒䱡䱠䱡厓䱡䱲䱡嫈嫏䱷䡿嫉嫌䱷䚡嫊嫋䱠䱡厔䱡䱠䱡厕䱡䱮䲤嫍嫎䱠䱡厖䱡䱠䱡厗䱡䱽䱦嫐嫓䱮䲴嫑嫒䱠䱡厘䱡䱠䱡厙䱡䱠䱡厚䱡䱽䱦嫕嫤䲂䱤嫖嫝䲃䱦嫗嫚䲁䱦嫘嫙䱠䱡厛䱡䱠䱡厜䱡䲁䱧嫛嫜䱠䱡厝䱡䱠䱡厞䱡䱦䱡嫞嫡䱤䱢嫟嫠䱠䱡原䱡䱠䱡厠䱡䱷䫭嫢嫣䱠䱡厡䱡䱠䱡厢䱡䱰䲪嫥嫬䱶塃嫦嫩䱱䱦嫧嫨䱠䱡厣䱡䱠䱡厤䱡"
u"䱡恆嫪嫫䱠䱡厥䱡䱠䱡厦䱡䱪䳽嫭嫰䱡懕嫮嫯䱠䱡厧䱡䱠䱡厨䱡䱦䱣嫱嫲䱠䱡厩䱡䱠䱡厪䱡䱡槊嫴嬏䲁䱧嫵嬀䱫䴫嫶嫽䲂䱤嫷嫸䱠䱡厫䱡䲀䱦嫹嫺䱠䱡厬䱡䲂䱦嫻嫼䱠䱡厭䱡䱠䱡厮䱡䲁䱥嫾嫿䱠䱡厯䱡䱠䱡厰䱡䱣䱣嬁嬎䱿䱣嬂嬇䱽䱧嬃嬄䱠䱡厱䱡䱩䱡嬅嬆䱠䱡厲䱡䱠䱡厳䱡䲂䱣嬈嬋䱡査嬉嬊䱠䱡厴䱡䱠䱡厵䱡䲀䱦嬌嬍䱠䱡厶䱡䱠䱡厷䱡䱠䱡厸䱡䱾䱦嬐嬭䲁䱦嬑嬠䱷䪣嬒嬙䱼䱧嬓嬖䱤䱨嬔嬕䱠䱡厹䱡䱠䱡厺䱡䱿䱤嬗嬘䱠䱡去䱡䱠䱡厼䱡䱾䱥嬚嬝䱡烱嬛嬜䱠䱡厽䱡䱠䱡厾䱡䱩䱧嬞嬟䱠䱡县䱡䱠䱡叀䱡䱶夕嬡嬨䱱䲆嬢嬥䱿䱦嬣嬤䱠䱡叁䱡䱠䱡参䱡"
u"䱶啞嬦嬧䱠䱡參䱡䱠䱡叄䱡䱭䰌嬩嬪䱠䱡叅䱡䱾䱣嬫嬬䱠䱡叆䱡䱠䱡叇䱡䱹䱡嬮嬹䱡濹嬯嬴䱢䱡嬰嬳䱭䯭嬱嬲䱠䱡又䱡䱠䱡叉䱡䱠䱡及䱡䲀䱦嬵嬶䱠䱡友䱡䱤䱧嬷嬸䱠䱡双䱡䱠䱡反䱡䱠䱡収䱡䱣䱤嬻孺䱡媬嬼字䱪䭗嬽孀䱾䱦嬾嬿䱠䱡叏䱡䱠䱡叐䱡䱾䱧孁孌䱩䱯孂孇䱾䱤孃孆䲂䱤孄孅䱠䱡发䱡䱠䱡叒䱡䱠䱡叓䱡䱡噦孈孉䱠䱡叔䱡䱽䱤孊孋䱠䱡叕䱡䱠䱡取䱡䱶仩孍孎䱠䱡受䱡䱽䱢孏子䱠䱡变䱡䱬䱃孑孒䱠䱡叙䱡䱴仳孓孖䱽䱦孔孕䱠䱡叚䱡䱠䱡叛䱡䱠䱡叜䱡䱵䱡存孷䱡扚孙孰䱣䱣孚孩䱾䱧孛孢䲁䱧孜孡䱵䕵孝孞䱠䱡叝䱡䱱䶘孟孠䱠䱡叞䱡䱠䱡叟䱡"
u"䱠䱡叠䱡䱸䪡季孤䱠䱡叡䱡䱷䰉孥学䱠䱡叢䱡䱸侞孧孨䱠䱡口䱡䱠䱡古䱡䱰䱆孪孭䱾䱦孫孬䱠䱡句䱡䱠䱡另䱡䱼䱧孮孯䱠䱡叧䱡䱠䱡叨䱡䱰䲃孱孲䱠䱡叩䱡䲀䱤孳孴䱠䱡只䱡䱷䧅孵孶䱠䱡叫䱡䱠䱡召䱡䱬䲴學孹䱠䱡叭䱡䱠䱡叮䱡䱸䴢孻客䱤䱲孼宏䱢䱦孽孾䱠䱡可䱡䱤䱱孿守䱰䯒宀它䱫亶宁宂䱠䱡台䱡䱠䱡叱䱡䱳偸宄宅䱠䱡史䱡䲂䱤宆宇䱠䱡右䱡䱠䱡叴䱡䱮䰎安完䱪䩿宊宋䱠䱡叵䱡䱠䱡叶䱡䱮䱇宍宎䱠䱡号䱡䱠䱡司䱡䱹倠宐宓䱹俄宑宒䱠䱡叹䱡䱠䱡叺䱡䱸䲍宔宝䱹倽宕宖䱠䱡叻䱡䱯䲌宗官䱠䱡叼䱡䱭䱡宙宜䱱䳏定宛䱠䱡叽䱡䱠䱡叾䱡䱠䱡叿䱡"
u"䱾䱢实実䱠䱡吀䱡䱹偁宠审䱠䱡吁䱡䱠䱡吂䱡䱤䱲宣寈䱡幷室宵䱫䷃宥宦䱠䱡吃䱡䱯䵇宧宬䱫乪宨宩䱠䱡各䱡䱫仚宪宫䱠䱡吅䱡䱠䱡吆䱡䱤䱱宭宴䱫亰宮宱䱵䖓宯宰䱠䱡吇䱡䱠䱡合䱡䲃䱧宲害䱠䱡吉䱡䱠䱡吊䱡䱠䱡吋䱡䱷䰝家宽䱡搢宷宺䲂䱧宸容䱠䱡同䱡䱠䱡名䱡䱷䪟宻宼䱠䱡后䱡䱠䱡吏䱡䱡捒宾寁䲀䱧宿寀䱠䱡吐䱡䱠䱡向䱡䱼䱦寂寃䱠䱡吒䱡䱱䳓寄寅䱠䱡吓䱡䱽䱡密寇䱠䱡吔䱡䱠䱡吕䱡䱸仼寉寢䱸乲寊寙䱹俵寋寒䲀䱦富寑䱯䱡寍寎䱠䱡吖䱡䱯䳏寏寐䱠䱡吗䱡䱠䱡吘䱡䱠䱡吙䱡䱷为寓寔䱠䱡吚䱡䱾䱧寕寘䲀䱣寖寗䱠䱡君䱡䱠䱡吜䱡䱠䱡吝䱡"
u"䱡徲寚察䲀䱧寛寜䱠䱡吞䱡䲁䱤寝寞䱠䱡吟䱡䱠䱡吠䱡䱰䱠寠寡䱠䱡吡䱡䱠䱡吢䱡䱡攛寣寲䱹仫寤寫䲀䱦寥寨䲂䱤實寧䱠䱡吣䱡䱠䱡吤䱡䱦䱡審寪䱠䱡吥䱡䱠䱡否䱡䱾䱣寬寭䱠䱡吧䱡䱡宁寮寯䱠䱡吨䱡䲀䱥寰寱䱠䱡吩䱡䱠䱡吪䱡䱱䰧寳寴䱠䱡含䱡䱰䱝寵寶䱠䱡听䱡䱠䱡吭䱡䱡撱寸幍䱹䱡对嶊䱶圿寺峝䱱䳓寻屪䱪䰽导尯䱪䯙寽尒䱪䬪対尃䱩䱳寿専䱩䱲尀封䱠䱡吮䱡䱠䱡启䱡䱠䱡吰䱡䱲憠射尋䱭䱘尅專䱬䲾将將䱠䱡吱䱡䱠䱡吲䱡䱬䬂尉尊䱠䱡吳䱡䱠䱡吴䱡䱦䱡尌小䱨䱣對導䱠䱡吵䱡䱠䱡吶䱡䱬䯪尐少䱠䱡吷䱡䱠䱡吸䱡䱾䱧尓尠䱶佺尔尙䱽䱦尕尖"
u"䱠䱡吹䱡䲂䱦尗尘䱠䱡吺䱡䱠䱡吻䱡䲂䱥尚尝䱿䱧尛尜䱠䱡吼䱡䱠䱡吽䱡䱡姝尞尟䱠䱡吾䱡䱠䱡吿䱡䱲丷尡尨䱯䲰尢尥䱱䯏尣尤䱠䱡呀䱡䱠䱡呁䱡䱯䴦尦尧䱠䱡呂䱡䱠䱡呃䱡䱨䱣尩尬䱦䱡尪尫䱠䱡呄䱡䱠䱡呅䱡䱭䳷尭尮䱠䱡呆䱡䱠䱡呇䱡䱽䱦尰屋䱤䱬就局䱾䱥尲尹䲂䱦尳尶䱷䴈尴尵䱠䱡呈䱡䱠䱡呉䱡䱥䱡尷尸䱠䱡告䱡䱠䱡呋䱡䱦䱡尺尽䱱䱙尻尼䱠䱡呌䱡䱠䱡呍䱡䱷傚尾尿䱠䱡呎䱡䱠䱡呏䱡䱤䱲屁屈䱡思层居䱶亯屃屄䱠䱡呐䱡䱠䱡呑䱡䱹䪿屆屇䱠䱡呒䱡䱠䱡呓䱡䱸䷰屉届䱠䱡呔䱡䱠䱡呕䱡䱷冲屌屛䲂䱦屍屔䱬䯷屎屑䱿䱧屏屐䱠䱡呖䱡䱠䱡呗䱡"
u"䱿䱦屒屓䱠䱡员䱡䱠䱡呙䱡䱥䱡展屘䱱䱡屖屗䱠䱡呚䱡䱠䱡呛䱡䲁䱥屙屚䱠䱡呜䱡䱠䱡呝䱡䱷叔屜屣䱶傑屝屠䱦䱡属屟䱠䱡呞䱡䱠䱡呟䱡䱳䱡屡屢䱠䱡呠䱡䱠䱡呡䱡䱷嘈層屧䱦䱡履屦䱠䱡呢䱡䱠䱡呣䱡䱶䴑屨屩䱠䱡呤䱡䱠䱡呥䱡䱩䱡屫岠䱥䱡屬岋䱱䴝屭屼䲂䱦屮屵䱯䴲屯屲䱡惘屰山䱠䱡呦䱡䱠䱡呧䱡䱷亞屳屴䱠䱡周䱡䱠䱡呩䱡䱰䲐屶屹䱾䱦屷屸䱠䱡呪䱡䱠䱡呫䱡䱶個屺屻䱠䱡呬䱡䱠䱡呭䱡䱱䵃屽岄䱡惜屾岁䱿䱦屿岀䱠䱡呮䱡䱠䱡呯䱡䱿䱦岂岃䱠䱡呰䱡䱠䱡呱䱡䱡捑岅岈䱡怗岆岇䱠䱡呲䱡䱠䱡味䱡䱷䚞岉岊䱠䱡呴䱡䱠䱡呵䱡䱰䯙岌岕䱳党岍岒"
u"䱭䳖岎岑䱷䳣岏岐䱠䱡呶䱡䱠䱡呷䱡䱠䱡呸䱡䱲場岓岔䱠䱡呹䱡䱠䱡呺䱡䱦䱡岖岝䲃䱧岗岚䲂䱦岘岙䱠䱡呻䱡䱠䱡呼䱡䱪䱬岛岜䱠䱡命䱡䱠䱡呾䱡䱥䱣岞岟䱠䱡呿䱡䱠䱡咀䱡䱡嵄岡岾䱥䱣岢岯䱭䲾岣岪䱶兣岤岧䱲拋岥岦䱠䱡咁䱡䱠䱡咂䱡䲂䱥岨岩䱠䱡咃䱡䱠䱡咄䱡䱤䱡岫岮䱰䱇岬岭䱠䱡咅䱡䱠䱡咆䱡䱠䱡咇䱡䱳䱣岰岷䱰䰣岱岴䱲弸岲岳䱠䱡咈䱡䱠䱡咉䱡䱽䱦岵岶䱠䱡咊䱡䱠䱡咋䱡䱳哟岸岻䱪䮯岹岺䱠䱡和䱡䱠䱡咍䱡䱭䮠岼岽䱠䱡咎䱡䱠䱡咏䱡䱻䱡岿峎䱿䱦峀峇䱷䦍峁峄䲂䱤峂峃䱠䱡咐䱡䱠䱡咑䱡䱮䲿峅峆䱠䱡咒䱡䱠䱡咓䱡䲃䱦峈峋䱤䱨峉峊"
u"䱠䱡咔䱡䱠䱡咕䱡䱦䱡峌峍䱠䱡咖䱡䱠䱡咗䱡䱳䫻峏峖䱭䱐峐峓䱶兡峑峒䱠䱡咘䱡䱠䱡咙䱡䱫䴗峔峕䱠䱡咚䱡䱠䱡咛䱡䲃䱦峗峚䱽䱦峘峙䱠䱡咜䱡䱠䱡咝䱡䱡忳峛峜䱠䱡咞䱡䱠䱡咟䱡䱸䱡峞嵙䱰䯭峟崜䱳兰峠峿䱾䱦峡峰䲂䱦峢峩䱾䱣峣峦䱦䱡峤峥䱠䱡咠䱡䱠䱡咡䱡䲃䱦峧峨䱠䱡咢䱡䱠䱡咣䱡䱡孺峪峭䱴䱡峫峬䱠䱡咤䱡䱠䱡咥䱡䲃䱤峮峯䱠䱡咦䱡䱠䱡咧䱡䱿䱦峱峸䱢䱡峲峵䱦䱡峳峴䱠䱡咨䱡䱠䱡咩䱡䱣䱨島峷䱠䱡咪䱡䱠䱡咫䱡䲀䱥峹峼䱽䱦峺峻䱠䱡咬䱡䱠䱡咭䱡䱫䳞峽峾䱠䱡咮䱡䱠䱡咯䱡䱡実崀崍䲂䱦崁崆䱤䱡崂崅䱫䳚崃崄䱠䱡咰䱡䱠䱡咱䱡"
u"䱠䱡咲䱡䱦䱡崇崊䱭䱌崈崉䱠䱡咳䱡䱠䱡咴䱡䱲妆崋崌䱠䱡咵䱡䱠䱡咶䱡䱲忶崎崕䱥䱣崏崒䱾䱥崐崑䱠䱡咷䱡䱠䱡咸䱡䱶惛崓崔䱠䱡咹䱡䱠䱡咺䱡䱦䱡崖崙䲃䱣崗崘䱠䱡咻䱡䱠䱡咼䱡䱻䱡崚崛䱠䱡咽䱡䱠䱡咾䱡䱦䱡崝崺䱱䳆崞崭䱱䰭崟崦䱣䱡崠崣䲂䱥崡崢䱠䱡咿䱡䱠䱡哀䱡䱺䱦崤崥䱠䱡品䱡䱠䱡哂䱡䲂䱢崧崪䲃䱣崨崩䱠䱡哃䱡䱠䱡哄䱡䱫䱡崫崬䱠䱡哅䱡䱠䱡哆䱡䱧䱦崮崵䲂䱦崯崲䱿䱦崰崱䱠䱡哇䱡䱠䱡哈䱡䱺倰崳崴䱠䱡哉䱡䱠䱡哊䱡䱭䱡崶崹䲁䱦崷崸䱠䱡哋䱡䱠䱡哌䱡䱠䱡响䱡䲂䱧崻嵊䲃䱣崼嵃䱾䱧崽嵀䱤䱩崾崿䱠䱡哎䱡䱠䱡哏䱡䱣䱤嵁嵂"
u"䱠䱡哐䱡䱠䱡哑䱡䱷侈嵄嵇䲃䱧嵅嵆䱠䱡哒䱡䱠䱡哓䱡䱤䱩嵈嵉䱠䱡哔䱡䱠䱡哕䱡䱢䱥嵋嵒䲁䱧嵌嵏䱼䱧嵍嵎䱠䱡哖䱡䱠䱡哗䱡䱦䱢嵐嵑䱠䱡哘䱡䱠䱡哙䱡䲁䱧嵓嵖䱱䱏嵔嵕䱠䱡哚䱡䱠䱡哛䱡䱽䱦嵗嵘䱠䱡哜䱡䱠䱡哝䱡䱣䱥嵚嵳䱵䮌嵛嵠䱸俀嵜嵝䱠䱡哞䱡䲁䱧嵞嵟䱠䱡哟䱡䱠䱡哠䱡䱾䱧嵡嵪䱿䱧嵢嵧䲃䱣嵣嵤䱠䱡員䱡䱪䲍嵥嵦䱠䱡哢䱡䱠䱡哣䱡䱹䭵嵨嵩䱠䱡哤䱡䱠䱡哥䱡䱱䳉嵫嵰䱪䰤嵬嵭䱠䱡哦䱡䱦䱡嵮嵯䱠䱡哧䱡䱠䱡哨䱡䱹䯂嵱嵲䱠䱡哩䱡䱠䱡哪䱡䱹䪻嵴嶅䱸䶿嵵嵶䱠䱡哫䱡䱸会嵷嵾䱶嵶嵸嵻䱸仞嵹嵺䱠䱡哬䱡䱠䱡哭䱡䱱䯭嵼嵽䱠䱡哮䱡"
u"䱠䱡哯䱡䲀䱦嵿嶂䱡巂嶀嶁䱠䱡哰䱡䱠䱡哱䱡䱶岍嶃嶄䱠䱡哲䱡䱠䱡哳䱡䱩䱳嶆嶉䱢䱧嶇嶈䱠䱡哴䱡䱠䱡哵䱡䱠䱡哶䱡䱤䱲嶋帆䱫䶱嶌巅䱪䷑嶍嶺䱷儹嶎嶫䱿䱧嶏嶞䱾䱧嶐嶗䱡宣嶑嶔䱤䱧嶒嶓䱠䱡哷䱡䱠䱡哸䱡䱦䱢嶕嶖䱠䱡哹䱡䱠䱡哺䱡䱶劎嶘嶛䱡塑嶙嶚䱠䱡哻䱡䱠䱡哼䱡䱷䴟嶜嶝䱠䱡哽䱡䱠䱡哾䱡䱵䱡嶟嶦䲂䱧嶠嶣䱽䱦嶡嶢䱠䱡哿䱡䱠䱡唀䱡䱱䲪嶤嶥䱠䱡唁䱡䱠䱡唂䱡䱡嬤嶧嶨䱠䱡唃䱡䱸中嶩嶪䱠䱡唄䱡䱠䱡唅䱡䱵䱡嶬嶷䱭䱴嶭嶴䲂䱦嶮嶱䱷喡嶯嶰䱠䱡唆䱡䱠䱡唇䱡䱾䱦嶲嶳䱠䱡唈䱡䱠䱡唉䱡䱡尴嶵嶶䱠䱡唊䱡䱠䱡唋䱡䱤䱡嶸嶹䱠䱡唌䱡"
u"䱠䱡唍䱡䱤䱱嶻巀䱴䄀嶼嶽䱠䱡唎䱡䲁䱤嶾嶿䱠䱡唏䱡䱠䱡唐䱡䱡墠巁巂䱠䱡唑䱡䱸倣巃巄䱠䱡唒䱡䱠䱡唓䱡䱸䲪巆巣䱩䱱巇巜䲂䱤巈巏䱳叽巉巌䲂䱢巊巋䱠䱡唔䱡䱠䱡唕䱡䱾䱦巍巎䱠䱡唖䱡䱠䱡唗䱡䱯丽巐巕䱪䪴巑巔䲀䱥巒巓䱠䱡唘䱡䱠䱡唙䱡䱠䱡唚䱡䱱䵮巖巙䱨䱡巗巘䱠䱡唛䱡䱠䱡唜䱡䱾䱦巚巛䱠䱡唝䱡䱠䱡唞䱡䱸䪺川州䱠䱡唟䱡䲃䱧巟巢䱹偆巠巡䱠䱡唠䱡䱠䱡唡䱡䱠䱡唢䱡䱩䱱巤巷䱣䱤工差䱷䪃左巩䱡嵐巧巨䱠䱡唣䱡䱠䱡唤䱡䱳䵉巪巭䲂䱤巫巬䱠䱡唥䱡䱠䱡唦䱡䱠䱡唧䱡䱫与巯巰䱠䱡唨䱡䱫伟己巴䱷䴳已巳䱠䱡唩䱡䱠䱡唪䱡䱾䱧巵巶"
u"䱠䱡唫䱡䱠䱡唬䱡䱯䴺巸币䱡尯巹巼䱼䱧巺巻䱠䱡唭䱡䱠䱡售䱡䲀䱧巽帀䱹仠巾巿䱠䱡唯䱡䱠䱡唰䱡䱠䱡唱䱡䱯䵊市布䱠䱡唲䱡䲀䱧帄帅䱠䱡唳䱡䱠䱡唴䱡䱸估帇帶䱸䶀师帟䱸䰤帉帒䱸䫉帊帍䱹佮帋希䱠䱡唵䱡䱠䱡唶䱡䱶坮帎帏䱠䱡唷䱡䲂䱦帐帑䱠䱡唸䱡䱠䱡唹䱡䱸䳂帓帘䱯䲳帔帕䱠䱡唺䱡䲀䱦帖帗䱠䱡唻䱡䱠䱡唼䱡䱷偫帙帜䱰䰬帚帛䱠䱡唽䱡䱠䱡唾䱡䱹倰帝帞䱠䱡唿䱡䱠䱡啀䱡䱸习帠帩䲀䱧帡带䱸䷣帢帣䱠䱡啁䱡䱰䱒帤帥䱠䱡啂䱡䱠䱡啃䱡䱳匱帧帨䱠䱡啄䱡䱠䱡啅䱡䲀䱦帪帱䱡巅師帬䱠䱡商䱡䲀䱤席帮䱠䱡啇䱡䱡愔帯帰䱠䱡啈䱡䱠䱡啉䱡"
u"䱹佑帲帳䱠䱡啊䱡䱿䱦帴帵䱠䱡啋䱡䱠䱡啌䱡䱸俰帷幄䱶婌常帽䱡墟帹帺䱠䱡啍䱡䱷伒帻帼䱠䱡啎䱡䱠䱡問䱡䱸佬帾幁䲀䱦帿幀䱠䱡啐䱡䱠䱡啑䱡䱱䲄幂幃䱠䱡啒䱡䱠䱡啓䱡䱡塲幅幆䱠䱡啔䱡䱹䲩幇幈䱠䱡啕䱡䱨䱡幉幌䱸値幊幋䱠䱡啖䱡䱠䱡啗䱡䱠䱡啘䱡䱶呎幎庽䱹䱡幏庶䱱䲟幐庉䱮䲸幑年䱱䰽幒幣䱾䱦幓幖䲃䱦幔幕䱠䱡啙䱡䱠䱡啚䱡䱱䯪幗幞䱫䳜幘幛䱶侟幙幚䱠䱡啛䱡䱠䱡啜䱡䱷伱幜幝䱠䱡啝䱡䱠䱡啞䱡䱫䳙幟幠䱠䱡啟䱡䱯䳱幡幢䱠䱡啠䱡䱠䱡啡䱡䱫䳀幤幫䱦䱡幥幪䱳䱡幦幩䱱䱡幧幨䱠䱡啢䱡䱠䱡啣䱡䱠䱡啤䱡䱠䱡啥䱡䲂䱦幬幯䱯䴡幭幮"
u"䱠䱡啦䱡䱠䱡啧䱡䱪䱊幰幱䱠䱡啨䱡䱰䲑干平䱠䱡啩䱡䱠䱡啪䱡䱾䱦幵庆䱷佚并庁䱷䲇幷幼䲂䱥幸幹䱠䱡啫䱡䱷䬊幺幻䱠䱡啬䱡䱠䱡啭䱡䱾䱤幽庀䱿䱤幾广䱠䱡啮䱡䱠䱡啯䱡䱠䱡啰䱡䲃䱤庂庅䱷偹広庄䱠䱡啱䱡䱠䱡啲䱡䱠䱡啳䱡䱯䲦庇庈䱠䱡啴䱡䱠䱡啵䱡䱿䱦床庙䲂䱣庋庌䱠䱡啶䱡䲂䱤庍应䱮䳘庎库䱩䱡序庒䱼䱦庐庑䱠䱡啷䱡䱠䱡啸䱡䱠䱡啹䱡䱠䱡啺䱡䱮䳉底庘䱽䱦庖店䱠䱡啻䱡䱠䱡啼䱡䱠䱡啽䱡䱱䳺庚座䱾䱣庛府䱠䱡啾䱡䲂䱦庝庤䱷亡庞庡䱶倭废庠䱠䱡啿䱡䱠䱡喀䱡䱷個庢庣䱠䱡喁䱡䱠䱡喂䱡䱷䴕庥度䱠䱡喃䱡䱠䱡善䱡䱷仦庨庵䱶仇庩庮"
u"䱮䱈庪庫䱠䱡喅䱡䱼䱦庬庭䱠䱡喆䱡䱠䱡喇䱡䱰䱱庯庲䱱䵃庰庱䱠䱡喈䱡䱠䱡喉䱡䲂䱣庳庴䱠䱡喊䱡䱠䱡喋䱡䱠䱡喌䱡䱷䱿康庺䱶刎庸庹䱠䱡喍䱡䱠䱡喎䱡䱪乺庻庼䱠䱡喏䱡䱠䱡喐䱡䱹䱡庾彃䱡槠庿延䲁䱦廀廓䱸䱡廁廒䱷䡮廂廃䱠䱡喑䱡䲁䱤廄廋䲁䱣廅廈䲂䱤廆廇䱠䱡喒䱡䱠䱡喓䱡䱤䱡廉廊䱠䱡喔䱡䱠䱡喕䱡䲂䱦廌廏䲀䱧廍廎䱠䱡喖䱡䱠䱡喗䱡䱡桋廐廑䱠䱡喘䱡䱠䱡喙䱡䱠䱡喚䱡䲀䱧廔廝䱮䳚廕廚䱱䱝廖廗䱠䱡喛䱡䱡昡廘廙䱠䱡喜䱡䱠䱡喝䱡䱪䳆廛廜䱠䱡喞䱡䱠䱡喟䱡䱡望廞廫䱿䱦廟廦䱰䳍廠廣䲃䱤廡廢䱠䱡喠䱡䱠䱡喡䱡䱷䤲廤廥䱠䱡喢䱡"
u"䱠䱡喣䱡䱶垶廧廪䱮䲞廨廩䱠䱡喤䱡䱠䱡喥䱡䱠䱡喦䱡䲂䱥廬廱䲂䱤廭廰䱷䥞廮廯䱠䱡喧䱡䱠䱡喨䱡䱠䱡喩䱡䱷䮃廲廳䱠䱡喪䱡䱷倿廴廵䱠䱡喫䱡䱠䱡喬䱡䲂䱦廷弜䱷仲廸弍䱼䱧廹开䱤䱧建廽䲀䱥廻廼䱠䱡喭䱡䱠䱡單䱡䱱䲦廾廿䱠䱡喯䱡䱠䱡喰䱡䲁䱧弁弈䱿䱤异弅䱾䱥弃弄䱠䱡喱䱡䱠䱡喲䱡䱭䱓弆弇䱠䱡喳䱡䱠䱡喴䱡䱷䰺弉弌䱷䨴弊弋䱠䱡喵䱡䱠䱡営䱡䱠䱡喷䱡䱰䲿弎引䱤䱣式弔䱩䱢弐弑䱠䱡喸䱡䲀䱥弒弓䱠䱡喹䱡䱠䱡喺䱡䱠䱡喻䱡䱼䱦弖弛䱤䱧弗弘䱠䱡喼䱡䱭䯻弙弚䱠䱡喽䱡䱠䱡喾䱡䱠䱡喿䱡䱰䴻弝弲䱾䱧弞弥䱡熐弟弤䲁䱧张弡䱠䱡嗀䱡"
u"䱿䱦弢弣䱠䱡嗁䱡䱠䱡嗂䱡䱠䱡嗃䱡䱱䳂弦弫䱹䯞弧弨䱠䱡嗄䱡䱡歏弩弪䱠䱡嗅䱡䱠䱡嗆䱡䱤䱧弬弯䱷䴇弭弮䱠䱡嗇䱡䱠䱡嗈䱡䱤䱮弰弱䱠䱡嗉䱡䱠䱡嗊䱡䱯䱭弳弸䱬䯩弴張䱠䱡嗋䱡䱶奱弶強䱠䱡嗌䱡䱠䱡嗍䱡䱶奮弹弼䱩䱦强弻䱠䱡嗎䱡䱠䱡嗏䱡䱾䱧弽彀䱷䧎弾弿䱠䱡嗐䱡䱠䱡嗑䱡䲀䱦彁彂䱠䱡嗒䱡䱠䱡嗓䱡䱮䮥彄彅䱠䱡嗔䱡䱼䱧彆彏䲀䱦彇彎䱷儀彈彉䱠䱡嗕䱡䱶塮彊彋䱠䱡嗖䱡䱡欋彌彍䱠䱡嗗䱡䱠䱡嗘䱡䱠䱡嗙䱡䱹亻彐当䱡橍彑归䱠䱡嗚䱡䱠䱡嗛䱡䱠䱡嗜䱡";
	inline static short motionLeaf[2428][10] = {};
	inline static constexpr char16_t motionLeafData[] =
u"侮剗倽啨倅喠侃卟伴刢信力倖咵侭勖侐傫佶僙佭倵侇傞侢傝倛僎僑僛仈佧乶佈亞体仈伯估伨于入乻剪些勜伎匛伀勤䯬侃䩽佺䩠佱䫠佧䭺佖侸凗佻凙佩俁佲亐佟侈侫僗俋儬俗儓倅億倝儋侬勍伨喨乥喷乡厵乮剡偟匟儙噢傛啃偊剷倱兛侎冐侘劢侑剒俣剠偋劀俑剡偽咬儎喦冒囌养囵亖刟亄嗹佖契傦嬛儺宩佄僽伬匷仩吆亣厄习匑俬刭僆啙傊喁俚勆佬僞俻副偱哧俱卫侎儒估偨倕劈偎呉侹凼併俍伽偅俒刬傴哺偨哰侵勷们処偟凫兟向優卋僤兯傚兂俚佛倔但倬伙值伀偃伋侭俬俓倲俏俺俁侭侮侭侇侇侅來侀侀佹佷佲佨俉俕俢倯個傘傉傒儑偶侸刯佪凤伽体伓䷏付伐"
u"偟勌傖勦偍侪們䶕借俐于儢䷭刼䶇剆䶂凳䵱凧佻僉作儗众傪令假乫倞亴剱伋嘧俩夳偟嬊假宵乭傉一僃丠侮乷佝仒侖伐偯亪倪亯傕仟傳人僉伺儒仾刀仩劦亱匍丫匏使傩俔兂傡冮刌冦剾兺仭僐仟刹仿卡位叭侦呐侭俁俟䷗偳䵜內䷷剴乡伓佌伣䴁侲䭔偉䬆兒䮷䫄侺䣅侷䠗俲䣶僖䥻冢伍冝今叱亦唦亡喥仉嗍侳冷俼勢偄匾倴厌偩叛余冹佺員俛囄倾垸偙堳俜剬偢吇僯咧凛嗕劳噧仜偎仓䷞仳䯐人䯃亖䳵佦儜伓仯仰䳏亡䲷乱丣伛佑位䰛佋䨎仝䭆井䵊仍倬仡䵞伽䬷价䰹事乊俎亍偤䫴倮䤠俓䬾俕䶎倖互儞䬍冚䤕儔䮗僴䷟倕利倸侂偪䲒债䲅倵何俱侉偯䰒傰䨵偆䱽倧位"
u"俻俺偠俇僁侢匀仳呗仏佲余佟买佈乤侇乍侇丒佾兕俕匛傒咐僀啠儔嗜俁偾俩僋倻儗傌关儼冲佪伡傆丨儐世凞串凫乆予佻伻严倃临偿乥兀乢䴓偦䭦傎䪆偓䪟値䫣偭䶇侥䯩亰䫋䵘䩷䲅䩸䱼䲺佾䮶佧䯦伺䱡使䲃佰䪀侀䢧佶䠥佹䡶俄䢮俙侧倣偼伆僘乿冘争刏亍俒冚僅勐儰勘兹剸刑剑佘凥供卨侜厏倊博傭卡伇傰仯偂伞侶係侘倹併位劥俉唟佂喐仰啲件唽仝僵䷭倢䳜伯䱄伕䰰佧低兔任儤人偈乹俋乬佯仅俰亄乹个䵕䷁䴐䵶䴣䷲凷䳽呮䱋啺䱔喽䱕嗂䷹冘䴮剓䲾凷䲼冷䳨凘乩倀䷖倭䳼傁䳟兲䴘刌䶁凱䯜吏䪔唐䨪啈䨪啣井丹亖䪣亅䡾亲䞤俏䡍亁乞亁䮅䷉䫸也䭕亭䮝"
u"䶉冱䯊劶䬈効䬆勍䬻匱乳僳乻僵亷僀仲僨伶僰份农予副䷧冦䶀傗䵛倫佃俴俆佤偮乷偙乫傗他佩剬作吡享名丷名䷴呆佢兺佛养伝儴仟冀亰几今俭仌䶭乽䯝䶭䭺䵂䰈乿傊丰侕䷾伂䶥佖䵩來伦储仜偘亄倥丯偙䷷傭亪侷乶函丷呬䶬啢䴃唲倊偃傘俹儔佼准侂剔侓偁兑儋剹兰动切勱劁匞佳䚲俛䏷億䇝免䇓兒䊙倌倦偖傚傻儗兌僰兾傭仴僡䶋偝䱤俄䮞佛䫁仺佋伝佄䴡佰䯙佉䯮仓䱄侘偟侒傗佡側传倢亼俺俁俷倊侕值伯傓佋僩俍侎光伺凈伎况仭冭仲冢佶個仅俌伋仏伭井侉倬佾偀佥価仾伪乚什丐亙倥侠傛倲兂僿凪冮分凗侂俕佢仲佊䷯伔䵲伇䵜依倬侘偟侗偋侤偀佳倽"
u"伤乭从䬆䶘䨉䳞䪘䰥䫋佡俩伦个伳䳨伒䲾仢䳄伎傋亇凓䶂刋䳌刵䱺勋低倚伉凨仿匈伏勣仔劭佻劕仆咜乏喉亅嘢今嘵买况䳗剆䱬厞䴗哏䶛啼佰侉佼亿佾䷲侀䶰余业侕倞侅偻佤傝佑傚伸傢侠僀侟冩佳別余刴但刷佮傾佚傣伟偩件偰伃偰佧伬佭业佲䷗佂丬伖亅伬凡亓凛乱冻亇决乴冄何倒伞儨优凬仠刾亏凶依剡严匣䶣勖䷽勀䷐劵仉价䷴䱾䵣䭱䵎䮀䳶䯣伭书仱䬄仏䧂佘䬄傎䰮伏丨伲䬦代䦹依䣭儎䣼临促䷵便上侮乡俁亽倒俠偐偬倩僾侫劏侀叶侭俈倔修佁倕乢傁乃僾亥侺侻偄侓僼侇刱体化仾侸倅倀侥偞仵兓人刘仭似傀佟僀倐健儳傭凓儥佶俶促倨傃值劚傶厏儽"
u"倛俺圴哯妓囡嫏夨寁嫽侅僲俋储倉信僀倚冋備伵刱侪吃俸呀傪另党厷侽剕倡另倈包偆凃備兎侶億俣偾倆例偢佭傿俱俽儧偱凰僠准凙军勌冶俁傯倕准偩刣儅刁冠凚侭偒俕倿倈侺偻侉價俉俓値偁偨僲偽初傛卄储䷺仩䴿䱪䵐䪂䶌䨫䶸䫑佡佔佇䶺余䳑侑䳠倒䵫仨佗伒亡伾乃俇义偠䷃侅侂俺佄充倪勧偃告偁倩偦傏侺儒伨刱亲厄乮偏倨儅偡冘修匽仁哉䶧俍俤俠依俫伦倞丮偒丏倭俯傇倦傮偰冋偆剾俯佳俕侌侁侶位倔低傇伽侟儖侨刂佻净侰儿倩儉俆働俳兜俱冀倴冮傊凌俟偑倓傰偨兲儵刯刊剒丒修䴋亻䲯䶶䳟䴟䴖䳩侠兜侁准伴儌伻倪佹係俞傜候傣偳倮兪侅刨伢"
u"侖傭侟催侾倩倒侷偮価俫俋儑公剰劷吾卅哢匵侥們俅光俵凶僬刞写剝佶仿係䴱俬䱨倸䴀偳䴲侓保俄佊倓主僉䷿儆乐佈亡佅䳼伎䱚佑䴍佩䶩侖偍俜其俓兺俲儂倪偯供佹侕佥俍伎儈仩叉亴侠俷俰傅偎偙兊傹劮像侢佽倷俵兜偱厖偉呫俳倾俯刺僬参內嗎凶墍僢关䙫刺䏯匽䊹卖䊾卐䌧呿䞢啂䙦呚䝃咽䞊唯䠈啕䞣圲䕾塛䒌壛䑽夅䓒嘨䥛垜䡙固䣲圸䤀坆䤍圅䪈夸䧗姃䮯婇䷜婷䶹咉䥠噪䠀嚞䟲嚘䡀嚐䢢图䦳変䞦妤䙡妽䙢姷䚖垽䲙奍䮺妘䭎姮䭒娗䭤塽佃媀伪嫊佝嬍佱嫰侀堑儭姫兽姳内妽写她共奴僧婱儏嫉刀宁勥寢卟䷈剄䴯哠䵉嘳䷾囒乚囦乪劗之嘅亍垐仲埛佖垺"
u"亭儘仱凁伙刣倌力傦卂业僙䶉刺䵗務也卫佂卢仾両倶䫚儭䥺厐䦿吐䬨串冊䶼冯䷏兜丫冖亐刭丑凡䶂剮䵯匪仡哣佨嘭䴱公䮯勡䬽匏䭾勽䯆匬丢凸䷍厚䷂厪乇卡亾卟丬冃䷡勵䷹北亽勗亨劢両僪䶲傥䶭倣䷜側䷵儩䴸儇䯝傒䭙傑䬼儚䮶儤䶨兂䴇兯䶋僙乩儞伮养䷇俵䴮乗䴳䴦䵀䳬䷃䵌䷭兩䵢兾䵬儠䶯偮䶳倠佚倉併冰俚剌傅刐儔凶佇仠伹䶅価䱡侂䴫俅丘伆冎亘匢业勡乳剽亇刾侭制倻吼傄哫傥唙僢唎伆儛仉呚仅嘊侖哣偛台仰刊冎土叻奣哜妸啙夿伳加佬噲伯垓侈坱俕坲佦倪侀倥俆倃倽倶僫偑佊倴佶仜俠䷑側䷱农三侩倊侤做佺僮俏兖傑军仐偃丸伯丳䷏亩䶟伌丅"
u"件刡亞卅亥卉佁卨俙厲伨储仗僘伒偗侘俳倬俲俶両倌䵶傲䳨僴亅兒俷侂佳佻佾佼佻倐使傦侯侷儞倖勵俳卂侪刜侏入俑僠俖兙侕傮佨俾佌倇偃冻兴叨列唉剤哽創咊侘僝侻刂侽割俜剃倄凱偘偠僤僾儙凳凱募卩厰侾傞倽剋傣厧儿周剈唖例侷侴侪倁俍僦倉冲傥傛倒兗僁僧儮冓凘午儃佺侼侍偬侽儳倊儚偉僅侔佞俀伺俔伢俨伖倄传価伔俲亏储䷱冷䶠勄䷢噬亣妖䷲妽䷾姙䶮娷䷱佤凮佹匵佈勺你劀俅剚侰兵俀冑侸傤俾倷偢倈侤出例剞佬傾佨侭佤俏低俗侻伍倧丘傄䷅僎䷑佛倎佫伶侇乪侪乗俖仙佑価侉䷎侼䱎侭䱐侲䴟侕佖侪䵳侠䱥侊䵌佾乲侣僖侖傥侳倱倈倈偐倷"
u"仞劥䷃咓䲅吿䰷咭䳩噼伟典仡兛付傉仑偦伧児佤伊佬䵑佋䴜伔䵽仗乌佂凾交删临傦乁侣丬侥倁候傐偋僁儖僗勀再協俟僾俫兰倈冔傢凪儘剈侰傪俿儳偓凓僀勠冃卯倈兇僢劈共厈劑唈叞嘹仚傕仧偽仏偙伒傳俼僙佴俬侮侯俐侳偫俐儱例侾停俔倶倐倨儙伳凊丼傩伷冖䷖凬䲡劙䯽却䮙䪝侱䞥侧䘸侔䚗侹䜒偆佳來侉侯侦侽促俴俶倳伒债乙僚䶴儀䳄刺䬹吢佚俌伽俀伲佹仹佁仟伃侊俪侹倛侚假俋倽偑俔依侻佣侩伯使伋俅仺俩劉倭凗偘兑倽兂倞儬倢僲伐冺䶞勒䳚収䴫压䲥冡偰刘僆劈傴勸僕北僠倛侟佬仳亦亿䷭伐䶛伟冑倱劣典勝剋劇凌凫元刞侭协亹厥䶥厺䷹占乽"
u"儛俷凭䵾劥䫖劼䭱剰丵侘倱俯俢偋何兄伵冎乺偂仒傯䮭僫䦷傩䭕偩䵙僥佈冲䱕券䨔剃䭄刐䷂儿佺函䷆劭䰸匶䯈匦䴪儞冽則匿势刿勅倓勆佪僔剐冄剣军伷凟䳔凇乺偘享僃䴍儙䰻儵䱜兖䳗俀佗俴介倁争倒亊倗亸冾儜勓協厹唐咗喒唝喟偹儰力元叹偤唒俧嚚倓倊俑僩亞冿严勩人又会垍倠墙們墳俵墳俸墲俽伀偗代俫伎伸俴伍倱亮偌俻儊倻凩侇匄亾叁亇俴偌倥侚傄伆兩伾剈佊侴偃井䶊䴟䭹䲎䲪䲨二侖佥俍䵳俕䱁倠䳞傶䵀佸僂佈儅伲催侸偙倝偞凈凍卧呍呫啒唃営嗋嚉侸傴俅佣倦䷊僊䵮冟䷼僀亨冣䱜剗䫣勛䪝匘䭣仯伻休伀伙伣偎乴劒乮侑偄侶俭偆俻劶佋句仵"
u"儰値冩俬劦俷咃俄啗佷俣佒勁偢夏卨姍南婂匹俇倍俾偆傋偟刅傞匄儶刲僗呦加嗠叶囬咃坦咯値傡倂儂偠僴僵兂农冒偒劦傕僾傝䶭偒䲉傞仌偅务傖厩傉傸偦丰偪佌刹侠午䵠厀䳥卾丳十亅俹勭倲呞倏具俧佝俢倯俠冪倂剕倫剑债刧偒凿侀入仳凤乙儤䶏價䳥冉佳倬伴儩仉冃乿凮丢剧俑做俳儈倕儾倷冟倦凄俦冒俟勊倲卋傏匓傫匍偈剦儲喳儹喕僘匚傃刅儒僀凚卺凪叿儸剽倓儖傋凎傡匹俸儙佶便伓俓傴勒再啀儯劍僩傔兌兩侠偰倁傿偶倃充侥剝偬侠傾俚僶倎倵儧侓刐侄兆价冫乡刈䶖剶䵇卞䵷俔亜俣䷱俴䷓僄䶞劗仄倚侩冏䵌即䭄叩䯅吇䴵億们剻䱼卣䯖历䷦厛倭"
u"倭傎傸僽充冁兿凖冕凯俵兣修刖侱剑俨剒倫勖偝冈傽劑儸匂冁匰冟匦僋剄写卫刳名勤呈卟咾倮冏傦劂儭匈凄匾刐卑內凾剟发務咂卧哛叡唾冠兯匇勱吴叐啥吟嗯厾倧傂偢仙偏䵁値䴮倚丅倍佋傄䯦傘䦕偅䭓倬䶡佁侻令假乎倝丶倍乁俱倖保偅侵備佡儭人儮亞倏偲倲侖倰丽倳䶮倶亄俿僵偉凹偽劌傟勲偰匵倆傅偯冂偛凎倸剗傟剼僫凂凜劶剁冂動养匤剒健儳償加兡勇匞凞呡冰俭儹俈储侯俲俴儮傃儱倳僼傷剥冥印勐吽厇咈倲儰傔儻像倲册侾刞倍僂丟凶䯷勨䬘咔䬗啨䭽俐俇倿丨僘䳍光䳎冦䵤佟傶伹兏伢兒伛儬伅兔位俰伎亶伏䶼亰䷦乬䷎佗停仾俎仸亂佇也佳伎"
u"侠僥侲僷侸儱傍儛光儌佁僢仉剔乻励䷮匜䷇及但偼伬冐伱凥佁刢仩劯倜前僑唙傩唠偗勺個凑偀刷傫厤偪删偉傦倻僣偎儵傺児僙僨偔則倳卋僝儇凓倢剳伩勆伝勬侩倔傆偵佾偂两俻䷱俎亽倛冞做刷偈僚倫俜倸假俬僙偑六傗凞僡凸儎冪偸倾儐偦凪倐卒修厥俗冯乱卥䮋呭䪗咈䵰咪倠兘偻匃亹吲䳊咹乣哚兲具倷半䶿哋䭯唻䲍啂侓冦侪匨䶂叺䴗咣伋哘兘兛光勾偄呍仗唣亳啌傉冠億劝刟升匵叅厅只厴劃僋吻冎哄刹啉劬嗐匧功倶咝俣啸亢喅亢唼仸凟侭哀乌嚓七垏仂城亙凌僢厸化咅劎哚倏唍中冷凚匙劄厅佢叉䲔叡两刊倀卾仒呜䱞哘䮏唈䵻偰付冏䵹唸䨾圱䢧埍䠒"
u"偣僺喇䴸墪䬻姣䱍媐䮾佘侖况冁墣嚓妢坺媧姵佁亊何伳叧刂塯哔妻嚭冐刍冂剿僢党侗俕仕俅兺剰卣剸唐偢噇仦囒傫兎劋匿吮咵势嘈冬嚧八冐僋厢佭啚䷯噆也嚏傱剖八厶吘吤咮哱哪啧哮剞凊咧吱喕啞嘤嘄囟嚖刜再叵厾咷哏啍唥嗓唆儴傽呾伊嚳丩垳乤堃丨刁兑叙厘唦唃喠哈嘞哞勥僶喈勦均劎墪儺奸傾勭傒啖倚噻億垘卦堆呇匯偻嘬剅墎叜娬卢嬃刡剾凔啀印嚶啬坆嗹堄嘅劣冻喚厔埅嗋塳噰夭囸勩儶嘰剻墶卤娃呇嫯啐勀冤嗰卿墼唛娗嚫媁园佼份冫䵾堐䡩妑䝪嬞䓱俤俿俒侾古䳬夲䣿婽䜽剧冋咳卯噾卄埏冸墫僽动僊啮僠坅众墧亴妅傛佽何刐儨壛嘌娖垼孪婞"
u"匚乹嚆䵕妑䶋孏乴岢䲫侠佀侌佨合剴壴嗌婂垛剦侐呲侷嗀亱嚸丟均习劭乲哕䷨囹仏墨佃奢乱剙傎呇仸啰䷐噠佐囿凞劃偑咕仜嗎䲊嚼䲛圕伌匃丷嗆䳯堨䷔姙亝嫼䷑匫乽嚇䷤壟亘婥倡宸倂務丝啽䯱垤䪅壶䮿姁䳵十仉器䳿壐䫹婿䭁宥䴁删們圤䲆姵䫂宊䯦岐䯰刂修奀䰹害䧿岢䨰嵅䪘垑䬾娔䩷嬑䮢宲䰏屌䮣劆倲啘倏埀亚夃乯妏伔剧僮喫偸岗䮭嶅䬅平䮁劷僿唝功垯傚嬢䴭峅䷺勽僄嗩凿墘倠峜䫙庉䭒劙侵咳伝垩俁姬僤媶僊匂似嘺伭姂儀尪劎崰凔剷偈啻俍堅仒妰仩媣侗卜傘囄剖姢厦尪哦崡嗗侹傝偓冢傚凇儺冎册六休倞仌傖伃傚佽傦儹停俆傅倒兺傃凢僲冼匟兢"
u"佬俀仪俓予侉亗係佇侜乶儍䶺努䶑勏䶄勜亲受佤傞任准京剋乴劄仏勯佬傚佚凖來剜倗副傋劑倄僬做吩僦喔催吆偻剽係凋傸咤儞嘚冶啵凶喎佄兎佇勾促反偗咔冔哨伛册伙卋似厘佇双倏吭伛傱估兕位兼侭内儋凎佌凉保呋付哵䶨厊䴬劺住佾佈乥体䵛佷䴁偅䴐佇侗伹亇佌䶓你䴘侩䳾倜凃债唰僁嘋傊卨偕兌侚侑你侞佩佄佣伋佉仲偐书刜䴖匳估厳侸厑付佡儒侂剦伵具佀儨俗兆佽兂俶另俎哥倒咺僃哻伩册似呿京喽交嗪伶噁似凢佼唓休嚞介噮伧噚佅佞伫仭伐亙体仏侲仑佗侵伟俠仅偓仛偼佻働佫俾佴側佮倮儋侽刑倖俺侐哊偁娇僫婥偢婖侏侣俐偧僊儁净凷剨劘副"
u"倒倩兰兺冨冒凫写啁儫乔凯乕凅亀凢习兺令凓䶥刽䶐叛䶢吁䷟呚伖啴井剙伔勥侕勾俭劥傳劄乙劸乼咞亿啿仵喩伝單䷻剘䷶匈丄匙丗匶乏厹債凊偽减働冖儰兼剢價儕凮傧剂傶剐傚刔傘凼僡劁僢厼儯吞兯呒匱厰傕副倨匝倗協俸卵共叻偶冽健傴傹倓先倇区俶凒儵匑似另俽呃傸吹偑兂剽削呯勨噅匙嗼去呏䫠匁䫛嗶䫪圞䬮坕䭚坕䳌咎䵔図䶩垬三埌二執䳏咆䱵唨䱴啒䱩啹䱮啮䷖哢乗哷伦唲倱啉儬喂乜哹乣囊事块仆垠佧堐侥哉佞又余厍佴卋倫卖勮吃厖啩吏喇吟啵唬咸匐叐勝另勿号匘厪卯危助右僜双倶厁倛升傟化呿剸吵儧叹俥叽伛厨乓呌勊喭偬嚦倯坵全垟僷"
u"凵吼冈厺冭厑准卙劦匈刁哃冥善冁嗡冊嗩劤唨刑咧剸嘛勵囱半囉发噼吶劙吃卄叨厝叮厢叵及厯卲咿嘛啲墾唟堾呸噍叓卯哹嘗喰妁喢妛咽嚄卛参唀噘嘠妍噰奖嗊嚸䣁啭䡨坨䣫奛䥌外䦪墚䲟垬䷍妜亷媛伹媇俗媛䮜址䯸壴䱏姕䱷奤䲧妬䮎塤䬀娥䪤婙䬝娤䭸娆䱵埵䯪孎䳁巢䴢席䶘幡䱃墅䰬嫱䶹尨伔峒佒尺亅堨代壡们夊众変侂奃俻堭價奰冞婆凝婽刑婷仓妎佰寙傄嶜僴巁儨嶖伧塀佾寜催嶶儞巙公嶩仺墴佊实倱崊側崣傟崐偀墌儡寘励嵠匸嵛发嶇俱壄偹嬩儑寙兾寡凴將偕壆僇宸兇嵩兌嶇儹嵗呌埛嘃婍场對坤寄垎孒呠垲喇妭唵妛啃妑啵奱呒垔嗠娖圓寎塉屷墫審"
u"叮圔哗塚喘奋嗫奮噿夔叟圖咏堨哑塨唄塣啱埊名嚯哢坾呧嚹咐噢哦嘒吽噋哮囲呹嘂咶喜唑啦吴坮喙妓噏娞嚍娏嚯姢剪嚽勐圓劦嗬卺喎吕哯剉塍卧媍呙孛响子啑嬧冣墠勑孪卩展厬屴叏岗勷墘吨嬕咿寗唓寽啀尔凸壨劇婠勹媱匴嫳匢嫼剝堄前壥兝垊兣嚡凂嗲刏墐刃始党天儴壤儻壑兼堎冶嫕僌媍儋媛僱媔凾塅勬媛匫嬔卍嬑卆嬲唺剉啝劂喵勆嗍勿嗯匊噣勲图区垛厃堭叞塴叽嘕劊噣勝嚾匷囚叝噑呬咇喞唖嚁唒嘋啗喒喌唸咯哠哗哖啶哙喃哏唾哑喐嗰囓圲圯垇坚域坤堉喜嚔噽塢嗅塖嘈塖噬堺嗢嘊嚡嚓嘖喸噷啼嚘啿嘳噰圞堵嚦夭囸多坚夻喬嘪噾坖嗗圃喘嚙嗔嚌"
u"嗸嗌垀埥垯墨埑壡堁壥嗢嘽埛壮墅嬧夋嬿妓嬒埵匜壇厲壎吴壦咯壑咆园哸塣嘚堩嘁墰嘮墼嘺圡唋壍囩墛垬墠垨増垎嚝咐噀啽噪嘏噿嗿嚞喹圧叨坈刚垞傊埝僓垺傀圦呻夵咉媥匠寖呰屶哊垽吚头厮姄劊婚劼婙剕圻哻変噣妥型婪塉嫀堓垆咔壥嗍壭圛奆垟奙垮圓咚多囅娦好嫰孹姹夌圖咤妋噮嫾奒寳寘孹婻囥呙妨嚡孤姍屺岿宧婾嘋嗽垤埙塗妸奏嬳夶婇䷌佖䴙䵒䳥䭛䵕䪜䶌䪔丂亠䷻䮞为䤯亳䣻产䧧䷏侜䶤佽䷌佨严佺久佳丫伻䷬䷿丱䵨亹䵳仟䵩乺傤义傹乐侺亱京仄书丹儺䶥冶䵋僃䶎倅䶚信䷓偊䶱僑䷝偆仴倄侞倇侯凭倡刘偏儷僩倮剃佥俺儃僈傗兩伿剔亪匎任"
u"俆冝傗努僁勗傼减僦儘佨伴佸乜佸䶵倫䴩偋䴅侘僩俹儰俭値偑佉僴仵侑冘俸劋俒凤偑僛傭倵侐傁侯倹俒俖倍佈偘伦䫣侁䤦佫䢮住䣽佾䥜俦似凹俼吷偧哕儛咃冮吼云剮佀啥俆圔俣噢倕喛伹動停嗾僾坓写嚖劉喛伢刱倖啉偙囿偰嘗儐啼众到侷唅併嘲伶唙侀哺伐刂倅呉傢唰儽哴凇吲伙乛倍䫠傧䢆劄䜮厰䟣伙剓佶咑侘商倎唄傊哏佲刁俄匂俤剋偦冒僙兓䱉侒䭝佶䭴侊䯤侸䱪俄乭儇乥劯䶎剛䴣冋䴣僖佇凫倱咮倷唺倃厝係剽休剨俚啰俓圚倜圠偐囎佊僷佫偢仙伳乢伡仮侔京倻乲偄乐侊乗伃乇仙佤刌佒剰伯养伌僤仾僷䲺傄䨊偧䠷俔䝜俸䝊僕亢冏之凤䶸儈䷥偬亱傶"
u"万剥䴾叒䰭厠䱏匢䯷剦䶂剑䭟唓䤨嚈䞉囿䜚埚万剿䶒啜䵟圂䵵坭䶕坞䶎删䯂吁䨇吁䨅呖䬿呸久偾三傤乐偃亝偹伹僕䶸僻䳢先䲲傎䳀倯䲍偕亗凎乾又乆吩乞卤亅勱乥傣䷫偃丵佷义仧䷒佾䴯初䬱呁䦵唣䥉唠䤋啂䶀冢䯈厝䩭哰䦯喍䦙喞䷴刔䶋咈䶚啜䷄唊丒員䶹冎䳂劓䲋劈䳶刿䴥劅传刋侬咹佔嘗伅啹伽哖佫刚俯咽侙唀佅厌仲勥伴光佶匉伛吏什叇伯厾佖儜佫凕伤几任冐价兢伻侶佯佚佘侞侏侺佳倶佇刉伭勤亞劷䷷勅䷯卆佲列佇博仩別亪儬乳具侏僄倫偾偹依儦俹决倵佣凋佾剋住冯佭償侼僾份偶伙偪伓俾仴偊伊僉佑僅佌倫佋伲佊亩低伢伽價伀俚乯二䵳乳䲦交"
u"伶僰伛剃事劯一剡乜凷䷖动䵵喴䷞執倊塲僡堣乔势件嘋俁圑倂固倚噉䶫削䳤唷䲎嗔䳷哮䵟呥䶕凷䯡刖䭟信䯾䷧䯹䵁䷹劓䷈噴乢奒侖嬮僞屜䷉劂䷏嗀䷜坽下堸乚塀䵞劜䲇嘽䳫妣乓尖偬巻䷇剢䴛听䳼呑䵛呁䶥呰䷍傾䴕儈䴯傓䵆僖䶔儛付刮仒咎事呬仐卯件句佀偛伏僈仩傌佭億俌兟以剎亸厾亿勴亼剱伀勜䷁倏䴿乹䵳䳰䵄䴼䴣䶪伜儻伥冢伪儀佯俿俉価俽公價匏僼剳兞儷净兆俿児僫劭兙剥劅兦叮兔保僮偛剏傁剓僥儶儷僞俠俼傑俸儱侽剠佛匼侉俈僼俫刂侹刽俢凨倀冶俪倖偔偹傼傻儝儣冹刀侪偕佤俴伲亀伺䶷低䷚俏僕俐儱侨偭俇依俲佽便儶価匎优危丧卣䴄召"
u"何僋伫冫们剕代刽伌刭佶俀何倢伙傾仼儘仪儕侣佳侸佸俌佧俱侎俹侵侦剬伐卿享儑亘仇乡仑伔凭䷺勪䴮凄䴀僞䲵傳偰兘刊剒医兾哚僘喉僣俅傫俋儮倌働册偼劻偶佊僇伷冉伾傎倌倅儤偻冑兂厒卼吹匦呆倷咄䷼俛兩俪副俼刂偙八僇入俊佯倗伪倻互偬乹傔亣倭侾僒俥僦伾僡亩僤享備侷凌倘刲來刽伦剀但傪关儖冻僙係僱亊僣侪傈伓儉䶧兊䲥兤䲀免䵐冁刎匈吊卌划印体卬仵冠侄勩乙卞䳄卶䳬匰䵪兣仞劄䶵十䲺叒䱋厽䳽刘亙叧䴜哅䮃啀䫪唺䭕凃傼叶匥唩厓啟兵啑佔俎剖便吥佡卐佡冻伏僩仉亯仰䬬侶䤪僵䩵償䯟個劵傏喒倌哩侷劂侍兢俉冏偕参偌呃偀午偕努"
u"倧凾偕勹俧儲侣佇佮仺倽勧偖哏侚刡佅佢伜保俴刍俻厫侙剱侕僨侟僑俹刧倮厍倔勤偺剆僥剨俕凞偗咶倃唝侚勽体冗個匎側喨俙勼侊倲佋偠佯到侑咀伧哫亶哨乄哞佫俳作倵佊偤侁傖侚僨侵冐倉劜倁凍偍儈傪僦俻军偳勳傠剖儧兎冨儀俧俭倹倦偙俊偱侏偹侚侪凮侬卣佗勞你凲侒兊価值俚冞倖制偦兘僔像侍偨促冣俱剮傗刭儱刐佯俢佥傪侇刌俀剑保刃佾倂侙僘保剈假刘側冿侃侒侯伇储䵟僦䷵僳他侃侍侄偁俩刐偷剎傣别侇侈供侩俶僦偐冔偠冺侚佧俍佄傄乣冓专剕严侑余侵仃偰䴙僮䲀兌䳥佟伌佑䷟侗䱶倏䱩偊䳦侉侪侜修俈偦倸傮傡傭佌䵂偄䧏傜䣒匈䤪咲䥀"
u"佹侏佾侹侷侲倜侷偝侽佸俘佼傲侂凩侧划俀冾倘偹傣倖兒伳劒伎叢佴俥倞倓佟倷亁傕乹僵亻俁僟倩养傭具凄冔动冂侻僧俫儭倔偺偩倡僛偛偉偿傕倧像们准䷤助䷍促侘俊书俫䶁倽䶠僈两俒傹俭僘俺偈偊俐傯俐匜劢坴噤壞塼姉嬠妟嫔佌刊俍呠傝喣儥嘱兵坉侁俔使俏侇侬侴侴倀俒仔凌乀叛丁吂仝压作厒他倬丝仂乌䷂亯䷱伛丟佛儵伉僙传佂伬亢伡佞侭兆侽剭侾刡俐冴俬八侗俿侩俜侺佱俑佅俳佻侎凩佒剻众军会儍伡儉侅侃來侂侂侀佺佺佮佬侍仲侠䷬俋䳥俖䴚俍䵗伥剴伱吵佛咐俏咙俑命俘凫侶出佳倓但仃估佣俙僳俉優侩俭侠伊例佾俎儎侲傦侜伡侄乭佴伥"
u"倻关傊冕偵侴偭乲偺俇典僚劏偮勩亾匟䷺匂伡佄俪人乎乬䳭丰䱍䷕䳈佳偰价伱乫丆䶒䷬䳲中侳刚侤勰佩则俛儿偈傆侉動伦呣不厅䶗劺䵖剢估儝亥僦乗偹䷊倕䷎侰侍劍併厪伏助仔冪亃兇侈刅佈办伀兏他偖亟倞倯個儒偂冻停勲侢叟佹佚佼伍侹仞倐佖倎侃俔侮倕俦偑俻偄偕倦傭倦侎侻侈侷佥信來侂侌佖俔俯假便傣係农俩刭個佇傃优儾伇兏仱儹伀公俹倛倶倰偋倽傊偬傠僈俒做倷儲偨凒兲刀剴凭俽儞催卡儾哪农唢凷啖侻倧倚俼偮倡刬倒匁你俧佫偤亂儩䷳厠䳑哟䲴俹傩倬儨傘兡儹冕冽凊借傆僀僄億僛剘倚劦俐俹侾像侰写侶劚俠區倝偔侱傢侮儺侃呩亵地企"
u"兮侱垛倳娏傢媲儖嬱兪儸偅囇力姮吉媠喝嬧嚎俠倃傪倊共俥勈俰叄倎俿做儆养刅剘勧剬厏劘俈俬倅倷傆僎先允刾儹俁偛俨偠倔偨僼偫刍偭低侪佅侇佭何倝佐僙佺倔侭傽仹先两则䶟勫䳱俇偋倴億傜写兏凗刌刑侑伬例亲倬仾僜侣兰俽乽傾乁丫亃䭀亊䪍三䱳仂刞久倈亦䳓亮䱡乏乮佴創伄値仱䴟乲䳗亃佄俦凅保保偈䶠俦䵖佺伜佟儑伞五伿䯔仯䭾亟䵃侁之俽䬟倉䤕侓䩂仚䯶伉僂亲亢丘䲲䴬䳏䳊也佌偩伄仛仛䳆亯䰶亢䴙佸兏佅佬侂䶐侘䶌倒亱便勍侅偒佯䴈伞䲡佛佇倆刱俖俦倜䳳俜䱗侷伥倎剢俿侨倞䱴倈䲆俰俆偳劖僨偨儯䴄儼䰄兞乀倎劷俗偿俭䷳俬丩俲傞"
u"偡会儌䮚先䤽僾䭰傀举傱仾六䭳刌䤈冤䭴冄丠傯判儿候刔䴍刿䰌删仆偯傓僘䶉儌䬜僗䰱僌企偃凡傇傷僆习僙䶍偷体丟俱乣䳁仙䧽亍䪵䷯䲣两傸䷝丮么䭵䷹䭣䳔䴤低倶佚䶫伯䮴仮䰗们䶋仫佨伫䰰住䭡佌䵣伬亩仚侑亽䲣产䩾丩䬊䶐䱙伌偈仛䵧仛䫝仁䭡亠䵭任介任䮀仫䥛乸䫏丞䳕从伌伌䰏企䧰乚䫪䶻䲁俀䵩偵䨳偷䦚俷䰪佳䷶侰䶵傌䨸傦䣸倌䮢侠䷮佥冿伿乚伻䭠亭䱢乡佪侭共俎丏倶䬌俻䮬俖乜侐丆俘䩩侤䤔体䯉佟乩侸乖傠䫪僘䣝偂䫱俳䶟佺佳俗䰁俗䨫佉䱙伌仾佩仐俼䭂倯䤚侢䮪伤久侣佢偝䯈傼䧠俾䲚佺侂保丽倬䩿們䣯侤䯳佷仧俯亝僒䫼儷䤯傁䰛倢伂"
u"俰俞俾䱙倴䩙促䳺俾倂倇偈偕䵎倬䬭俱䲼俭佥倀伶倥䮣倈䥏俀䯘侩仴偊偘儖䲷内䨒儘䯌八乵倲䶱兴䨭凛䢶儻䮄儩䶺傝亊冾䬇剶䤪凾䮷冫䷧俺傝傸䴎兵䩺優䱲儀価偐儃傺䶗儌䫰僯䰸價侥偗佬僞䯐儂䧚僙䱿僔侖傠仈兣䬸凬䦉兽䰃兞仚伇兑仌何九䷦䶼丑䷂俜佸傣侸亢倗䴑儅䴷养仃佳便侻䶰俟䱟你䴄佂乱估信佩䷦俜䰤偻䫾儘䪩侯冮伿儯佗佪侑䷄侭䴺使倢侜东俨䱥侽䲆佥䶫佖付俋䯩俊䩽佼䮑佭䴦偅仂儎䭏儑䥟僡䬣僵䵏企俳亥䵮东䯌䶿䯯䷃䳟伶侵俏䳋俸䫣侘䮃依䳞伎俗仦䶚伡䮫位䬻佔䯾佝伃俹䰑偗䩶倎䬊倬䰄佤伓侗䷔侬䶂倖䷥偉䷼侒二備䰤儳䭻免䰻冐䴒"
u"仏佈佹䱁俘䩜佲䭀伔䲽伮倥伎䶦佂䱿侣䶝侽亃俾䶰克䩖凑䤜儕䯧倂了兵依匣䶿呐䲙唍䵁啍伛侊儤侞充倕傈傘俥偳侣佩你作䵉佅䰃伫䳸伊丿俑傶俊冇偤勭僋另儡呌俠偓倴倩偼俲傸倍像做依俅俟䶜偋䯓傗䮬傓䲙佁伲佛䲫佬䬋位䮝侷䲟佤侓倀侍傫俊刭仨吅䵐俄俣俦亹借亜傖伢兯体俇傩俲僜傕刌儍劤元劅保傊倫偼僨儔刊凿刺刵価偙俯亂偿䳷僃䴅儈䶚偤傿儐僉冹傧剾僊効僩僐准儫劰冏华凾厵刮吁儱兯凡劥剢厣務呋勹呦偵俒兎丢凛䶄刍亅刳侸偞儵僚凕兯剶冭勚凈勹僀倧再主則䳆劐䵰劝侓倏傆停儈傂僶傡僥储僛則兄卬印叉呬呃咯咬咟冘凶卖凨哄凷喧儼嘋刐"
u"冘亜占䯊呲䫅咐䵴咬偈兑儍匹佢哥䷟喩五嗧儹冶傣勊冐単勺叟厚只厐剠䷳墭䥂婇䫣寝䮣峾䧼减兗叒備啯体噎侓嚱凚侣倰偞传儷丳刖䷵勒䷼伝凢佱即俱叞僄吓共各乀侙䷓䶩丈䱓䷾䯫乔䰫俇佀偿䴃兼䰞匦䱵呗䳟侣佳偈䶼僲䴓削䷇厔云侶冗儝厢刭咄卤咻吾呡侰值倈佂傗乫写亁劶伉供农僃匳军另剫呅劰吽伏劯侳嘇傄堤公妕凶妰伩伊俣䳟僧䮋凎䯳则䱍余傇佶傍倄傱儀兲净兖俍匎兢媂勅屌吓崘唤嵖俥凸傘十儐厩凂叓剓叭侥冸俄凷倿冂党冭凪冣伮刨偏唊凋嗰卍喪友喡丆侹䴍䷒䴃䯲䶇䪯䷡䬪䵵亁䮌䯑䩄䥹䥿䣍䦘䢵人儰亻勐侁叢倐吇働吕佣刾冹哇唏噻囅囇土嚧"
u"乄佶䷥䳠䷊䭁䷦䬉亜䫗佌力俘奉儣孒劻富卵宍侣傂倉傌偶冈儡勫剱吮亣䷗亲䪗亙䦡亙䨮东䪭乩仹之䰮亍䪷佻䪋俷䫐亻偣亖乫亾䳭仃䲳伾䳞九冢䷡劐䷀勍䷱北乊卸东劫䶋嗣䷆堙仹妝傋媦䶱养䱞剛䮋劗䭬匦䮝卩䷐偿䲸俯䱦侀䲁侒䳟侹也劤乫嚛业堞乴塤亓堿佋劒傆嗪兰坮劗埓吊垊乭凭上厈乂召亍吙亨吚乖剮亲営侽堝僲壵別奫䶓冇䱟兽䰡偸䰼僄䰮刨䵇侶䮸䶾䫙䰷䩹䰇䩡䳗佤侩傫举冡䵗刘䲲劥䱨䵬冒䮺危䭀呧䭵哾䮱哴仛割估啞俆嘼偲噒儊嚺乌凬䷴勆丢剡亚劔伪匫䷡儚䷟仯佞䳪俶䲇侭䶿䶯仁䭬䳎䥩䭱䠅䪅䟈䩇什冫俱喂僂圐军囲凊坋仙刹俄噖倻埋偗埱傜埇"
u"不冷䶆嗃䶓埍中堺仠塼䶌儣䯃劂䮸咐䱶嚧䲣圯仐僢亠儹仇兘伕冣佟凎乄倷䶵义䶿䳡䷮䲓乧䳛丧倭乚剮仞咝侗啕俰哕乣伓乓䳴亼䰨佖䰾佗䳝个儋䵤佁䶰䶚丮䴀京䵷住倆俀侼俍俠儅倿冨傒伉儺伺兜仉冴乂剫丩勼以习伃䫪乁䦛乗䨰䷇䩒侷伫假䳡僳䰒剒䲡厁䴨佄候仗亲仈䶖仹䳚佭䵳俖伒偸䳛儬䰕刓䵠區不俙仇傁䴍僰䱲儨䶗凞乘伙亟佣䮐仹䦽乲䦲临䩩侃佼侀䵟侀䯞併䯘伺䰽佱付侦䲵俅䰅倁䳥偶䷄例倞侀享侶䶰倅䷏偬乑份侜会䶂伍䱹以䴔仐丨乡偄䶮併䴢侁䳞傸䳔兆佚伓侢䶩侭䲯侭䲄信䴫以俐伪争佞䶟佛䶥佫䵳亚仨井䯘书䥠丏䢭䶸䣨伛伹伳䴣佟䮬侌䬹依䭄"
u"份俦会仗优䶷价䴽亭䶅借俢僨侙兿侻匇伺吅亮佨侇侜会俛作倱佑僛仐侧倚侻倢俸俰傿侑兌伀伎偝伢們伉俴付侹信䷽偵侘免伱冱伇創仅卄䷫侂凌侶厦佪哉佞唾位喽佁劎仑吤丱吚世呷乲喛佥冘伤写五儰且僱䶻儏仑刢䮪儗䣇俉䚹侉䗷侩侌僃侅們侜佮俌侩俸偵伳僊伓傛伜傏伴儖住凉侾倹倩侰偨俓僙倁僳偨佮傦佸偕侵侷俖借俽僊価傏俑俿個作傆侫僺偎侐劼侺咫侙呸俌厯倠受侦冲俄僌倸俺傫偄僡儴佊偎佁佸佄他佢仫俆佨伨傠伞僉伜儤侚儮偋傶佧們佮伯侚乬俠䷶倓乊俼俩偌俔偲偉册僓剡倄佁凜乕冖䶲僚䴿僱䳸僶仼儗乄傦䶣偾䴀僅䲊僙作候佞佻伭伜亸仭乌乼"
u"住余佑䴲佐䯚以䯉买䱴佢仂俄䱮俑䬆侵䬢俌䯤伾傉伔仏伶䴜伯䲼伯䵖伾兡二俞乆䶬䷲䲋䷜䲾侺侼俘他俛亍倂䷛偃䵬侗傎侧傏侼傇修偾假偷俹凧傁县僘呆僣吭兩呙偮児兦剄准勤労厹厘叹佉俏仗倩仃傒亥像亁僬企傖亏刌交刞争劁侰劒佹丳俑䵟俻䵰傔䷕功传亼亻业䶣三䵬䷢䵫乕丄俄傱俢剹倒厕值反傑厄侒僩侪冔修儯倳克儒凕俰佤傮侴優偑养偳卝傇侜倴侘儨佈兛伥凇侘刐乙䘹亩䎖俨䈬偕䈃傛䇤傦䙑冣䍱单䆟又䆬吴䇄侦䘬偑䏣剫䈺勄䈺勮䉓䯴䜉䭻䐱䰛䉰䱝䊹䰱䍉什乊伝丯侾亞儛位僴倌俻他俦伓佸佔伹侻佊倪叄䜱吺䙕化䟮卉䢑厳䤢協䚬吋䒙吐䏩名䏮吁䐙"
u"哈䥵嚓䠤囤䠪圀䡆囵䡜嘻䦍垰䢜圣䣲坤䥄垧䥆嘨䢽垺䛝塇䘅墶䘭夈䙪似俏伡保伿俭侥俢侱修䬥伜䟇亅䙍临䘿丐䚖乏俄俪便俧侶俆俒俠俜俯位俙伍俩仁俎仅侽仆便侟值佷僲你兔侃凃侒凪侾侟俫侑供佲侧伢俳仠佼偈佰兪佶刃侒出俯凹佴傺侟匝俛咣倨喤偟嘟䬫侄䥭侃䤵侐䦅侵䦚侻䤭侃䚹侁䗫侂䘽俑䚳偂䧗侈䞯侔䜆侎䝦侼䠗俞习個丈值乊傶亖儭亲儐伛倸佨俳侖供倵佨偽佤䴕侗䱂侜䱏侯䳏信䴁倇么僄䶹儎䶈儾䶯免䷑兢亟偉不倯䶻俲䷟俱䷐倜俁傀侘偓佣侺何但佇伳俯倾候偌倰偃債偄儞倽嚶佃圃伨嚡传嘗位嗎你噈元噴冱噐判嗷制喠刷亁儑乗冃乄冕事凒他凤"
u"伟凍伙勃伔卅伵厶伣吠䲛來䭿侈䮕侘䯮侳䲘俒俀傰侯元侤冩侩刘俀剬僸侞傐侰倽俚偀倕偶倕偘儳傊刔傭剟僸劐冊劬係凉倣叿傃啘儇嘎兝噚䷊使䵱佻䶇佱䷄佞䷽何伐冁众凛佹刴倡劄冃匕倖停儰兘刺凼匤制參創䮎侰䧷俆䦤侸䦤係䦮俌俖偆偸僈兯儣劒兆卐其佺僻俾儼傶冄又勈哲匵垵䴷奱䲡妝䱺奸䱪妭䲊墙佳媎佢嫛佰嫼係嫦倢堀冣妒刊姁刦娑利姭刻仧偫仏偺仴倭侗僉偏僜亃儴乄入乱凎仱卿侵吨仸俵仪俌伝侹侣偼倡僝仆倂亙侣亓仨伤五倭云佑俙佲倸俥俧偿俄億係侗倗侑俯俎侸儻仚勃仌俁侧俣俻假侩剓佤吤伉俒価倀俚偳倔劲傊吓僞佟傠众僖伖俵偰侈兾併"
u"佽倰侬偰俐偩傹傠制僅伢兎伞刄伻劜倗匀僥卨倶兜備勆儽厳刼吥劰呩坮傃塊傤塥偶塶傠堭僓侌乶俒䫻佶䦵佗䮆佗䷘倒伫僝䮹兼䥯儼䮑儠䶻佯劓你俣伡䳙仞䲰伈伙偔倛儑亾凝䶗几䶓刂井僥冧冕冺凧傂剁俀剋倴倂劼偊哏倀凩侫侐侪倞倌剙偊兲倮伊偉䷎僲伜侞儌侵刴侽卓俿叨俹取倾儣傥傃僞侣儉侀儫偿偓剠僝吼僆卢僨刪儒前僳劁凈吃刾味势和匓哮偨傍僕偨兙偏凋倀凌倥冦凬劒哋匣喕勻咔厔唴値䶆倵䨍傝䣸偧䮐偍䷒傧䴙儢䪯儸䩸傜䱢偗䶯儱傼剋刋勭儊厤傔叧傖儲佣剴䶮勽䷜勵亙劬侳先刌剝呁勌含匪发匩吚冲刐勸咿卥唒吲啀哞嗒凤凐叛厉唅叡嗃厠嘕叫"
u"僭乀別䫲匳䤫厪䮘变亚內俴升䷶呱䲼哫丵唙僈叆傩唜劻喝剕嗤僒噄偄傤倀准䳦剓䪑凎䲊冗仾僭凛刚凪劚侱匑乯匥佄儭刂剎勓匙匬収勬吃匒刨侻叅䳫哂䮣喋䶒嗭偄剋傯呅乤啞䳔嘩仉囨凲凷儠吓凞啦便嚄䷙圍仅刣働吝净善儝嚄偓圁倻刲僳吣倬啨䶾噥䲻嚯佗傐储噶䲙夹䬦婦䱦嫾䯢冡偔咡休嚜但坮侶垧他创侥喒也坑丒塢侢壄係堤䫨姙䪽媂䲽嫾䳮孒䳃倷俉僔伡兆亃冇也厓买凚乩吔䯄嗐䣷嚷䣴圃䨬唋䞢囘䖍垻䕊埭䖁埴䖟嗫䡕埸䘻壪䖬夏䗅奭䘋块䪵姍䢕娰䚨娷䚌婞䛓坨䩵夳䤍夫䢶奡䢬妙䡽團䨻壅䤸墪䦟奅䧥姲䦠埲䯼婴䫮孤䪮寳䮽屏䲁俫僭俒傚佾佼俗伕健伛"
u"倠傑傛儾僺冶凾凟勾凜傼偱华卲啧啸嘵嘞嚗囎俤傫倏党倁凥偒勨僸厎俆傞俦僋倉價僆儿冑兂侬侑俬伄偌丄兒䶖劃䶙係伬倈䷹倵䳓偿䰰儔䰯垐偾壾儸娛勏嫵卶孡叺供伨剶䴸堘䤾姨䞍嬗䖙動乗喗䲮基䮓如䱿媅䶦劋兇哼勋囝刡堮僫多僲劝冖啙卵圑唜埓嗏塸嘾侙侫墁嗢妢圢嬒姸寻尃佲侈其儂声嘲娈垦嬭婠佞伃佥佮叞劤壈嘢娊埝侦伖侴佨各办墎嗭娰埞剜佱嘿倍妬兠嫐剔寈冲况儉噗久媀䩛寅䬼峾䯅勻侂嗀侎奚儺尬勉峰勨劷僾唡剗堅俐孰䲍崀䵸卶傟嘶剿墒叢媪咩宍哎倲偝儧儺凞凯则凿厺凓侄仩佘了佹乪侨乮兴仠作偼伾儈併儖俻儓剽兌乱傹䶝分䴛剞䱸勃䲓压"
u"仕傠乖冬丈凟䷻冰伦劫仠俸丯個並俜举倜亿偏但仿佋乃例䶥俹䵏儬䵼俍件傣䶱儌两元乔儋䶨佸僐侍务倐卖倴厫僦叁佈侀伨侍佐侉佉佊倅佩伬偛井兂亚刟仍匀人卤侰僟俭刟假劍僓剎剾刞伭儉伇劳令卛亲厘仰卲伺兌佀匍佂叓何吘俪和伫僄伏冱伶剈佑劀侗匬䷺刹䷻勪丄勪䷲勫伂卅丿勇二唤伸噄侒围偃坴一剄䷊務䷖勦丗勢仇匬傕凒但净伱價俤偵免俊充删全勻冮厝凰叟剘升倥勇倚及偩厦傽卸匦卌傍凈傞儼儅儎写僈剷傱倝剜俄劮依勐你勝傩勰僺剱僔厫傶吇僠呔刷吩傯勁兂収冇吐冲同刖匷伱停侫值侼倍俞倌儊俋兙俓匵乷咘俷啓傾啈偙假冇僀哾儖噽僄受偱兢"
u"凼兗呏叏嗽囡嚄坨囅嚽䬕勄䩣啯䩆噊䩤嘼䬔嚢䱦呜䱪嚵䱶囮䲡圄䵱坞䮕厬䭐凄䮑凰䯁刁䰔冧䵉哞䷓喀䷷喳举嗞伖噩佽侄偪偵僽偆具俭势偐侦唳佯呐佻吇俣厣儬区佲唷保圤偨埁僌埚兯塃佬唶佃啭伭啪伧喦伻啱䤗唶䦋圩䨔央䨝壦䪤報䰹垃䳥奨䳷婉䳺娃䳻姷䯁坞䳅夤䶿媒亀嫏佖嫡䨟坒䥀姀䧹宙䩍宾䪧定䲑塪䱓孝䴺嶁䷳巏亍巢中壖丱宰亵嵨仱嵶伢嵷佶壐俺宲僉崡儆嵙兔嵷亂堟仼备佚她侮妏俽姀僅夅冩寀勅崜卌崭又嶙傃墝儒嬛兜寥再寫冿家傽堑凛妒勁婡匫媩匜媲偽剟僃凖儥凰冲刬刨刢凾哇劐啂匫嘷厁噜吵喢刁咘凧喂則嗕劳嗸厛喩可圃咨塾喩始嘨姻圛妅"
u"县嘂及嘥呺噱哚噐唕嘏劈垱匔墤却夲叐奊启夐剩嚷勀囙匎囻匱囃卩囊労塵口嬲咈屈咜屪哂屾匴垘吖声却埔呒堛哭堏劚塔勔姾冺央冉壍兰壖劔堰吆嬠哃審唰寨啲寜劬塑匬婯勫嫝勖嬒动孌咡埔嘵婛地嬣坻嬫埨嬮呒圂唙塍呣坞咢圮哪坠呶坴嘍妞嚕姰圖姓坥奻咎埉嘗娄囄嫋囸嫶圕嫗呰坵嘞姏坉孤塣岽墕屎侀侄侲俬俈倔偲偟僷僋厩卞匤叟卶叹厁厤厕匷喷呦喕呮喝吢喆又嗌匪喣吞啶啄喥啓嗻善噻唋唯吋圇吘墧唆妎喆奵咵喝動單偫喱侌嗲依嗷仴啮厈嚢僋垛倆塜凂墾兟咆呏咅喏哾嚐啛嚭嗇嚍呚叅吣厓呩厦呾厕呡卨喉呭嘡啜嚵嚖坣囜培噴命向咆哧哋噌唓圊唃均"
u"变卶唓噵喬姒喑奟哜噵噓哸坺囥墆娱壵嬍塊墠品厾唱否嚼咎坝哽坿問倏倒倣倕倢作傷伷儗任坯厾壡咛夌員夳哛夣哠嗝嘀囈噫嘾喖囀啦圚啎噍嗜埑坾埚埬堕埞塀埪唏噻嚦壬嚿姢坃娪垑婅啪嚤土夓垀嫂埔季堳孓嚦啘墚坦墔塍墤墝壣壿垨呹奔嗶夒嚽夝圌売囶囻咈奿嚮媣壱孽嬟媷妰圣咆妾嚏宒妕岪屛寪媃嚁嗨埝场埓坶塖埨壞執埦含姃呸婃勆媬卥嫄卌亨凴了吐乏咫乬命乻吰乱凒下勅䶊冗䵊傟䳱偭产剌仵哛佡嚫侲埊偀塸仰剥伅哔亅啁亖哉仾咢亩刔丝卫䷇匳䶶劵䵽劷仃債亖傱亹傀仳傏仲傣企催伓偺伓偽伾偸佡傯乫倅䷵䶞䵷䰘䴀䭵䳴䭶乵剘众唴偮固儎埆偓囨"
u"䵦则䭱吕䧁哑䣏哦䢉哾䶽刧䱿呖䯏啃䯯喅䰥喅䵫俪䬴䷒䥠䯑䢙䭥䣅䯩䴻凮䫴吁䤊哶䢪咩䣝咒䵷儘䲃俄䴞䶮䵺䳡䴚䶷乻佋上䯅䴴䧲䴻䦴䷕䥈仃乌伭䫘佤䢅仴䢿伎䪃䨋侀䟨侊䝡佽䟍佽䠳促䢧侂䘄侄䔁侄䕻俹䘞偛䲀侄䭗侇䭟侫䯏値䰣倣䬤侄䥳佾䤠佫䥦倇䧈倉䷬侳䶇俏䶎俙䶶俑䷣俕侗兣俢匂佯勐仿儢仙偙侭刼停啗倔喾侤卮伺凞侢劀俊哘佞叩会凙亓儣假勛儘嗗傃吿俪兢佤偵仦傰亏働主俿丶伄䷴仧佹則侭呗伇呶乾呰丰咀佛僗佔儹仚儴也兒乿冃做勝傒咙俴冱侟亚作仯倘勔傊叼偅價偊仓倪俛俒勍俫咍例凤佰侢伛偎偡匡傶唖倾剨倱俾倜傓侮刋佃劮仌冞仐八众処"
u"侒勍佻咭世台䳐叢䱽咜佌儃伷僺伒偻仢倰仦做伀儫仪僑亓傀丞個䷯僥佪凊佣刯佝凊今凖予匓伦侎佅享仩乗乣䷦䷫专侘剴佫厵亊叚䷱吝䶉咝佈冡伋冮乖傧䵺偋䶄働俎凛便利佼倢低仑伀俒俭勋俉勧俅侠俣䵋侸伋俔凫俎僊俌之侴䵱侒佴佳凱伊兛令仅亷䵔乷从佖乘侀䲙仕䮔䷑䮂䴛䬶佰儣伧僿伣俉伢乾伤䷋侤冯佾凨伌儴亰僢乢僕侹兯倧吞俶哇侄卒佃刮俒册倅勷侟凩佤傣佤僕侀侭佹倊佰偩佨傁佁傒佼侭佞偸伤刑伈劗仙劋伞佾仅乞伃丏传乖伩亴仕䚴佃䏉偰䉒偽䉉偸䉑侒倃來傞併僛佼傱併傶俄佫俶佳個佐倠伾倧佋倨剓僄哦偷唛僑収僫吅倂凢僦吪僆厮傄冹債僼"
u"使劁侘喊以嗐乲卙丣冼倢勅儊嘎僂嗃偄勃俶僤侺兤伣刁仧傜仮侁亷侮俉剨佥叶们勿仂冖乵儳偊勤僴喳健叁個儙俌储偈匈傰唓們刁俊佟侷倷侒俋侍俋佼佹佭伭佡伞俾俉倝侳倝侱偲侻傲俛俋俽俗俑俍佖俄伢俇佇俯劖侤冸佭于估䳣伨仦侉侑侉侓來侊侃侏使侦侧偨侂傋併俚佶佢佡侽倹偕假儊傂儫儳冚冇函倊倛偒俵傆侾僫侰儍侼侊你佸亊佳东佡个伽乧俖僝俢凔俢刾俸剼俔剘例偩佸儞佔兞伤兒仳儁何儢仠劇些劰乧剜䷖劰侤儂侶凤侪刘供初侅刡依催侅像佦偪伾個伔俙佷僆佱凾佻剛侄剛佌剃代休乘仏䷹亵䷙五世产侚俔侮信侱侻侓俚佡俍倎俾倚便們佐倣佒倛佾"
u"呅侾吚倎叱傦卛傳匂傏偤亴僄䯍僴䨢傳䮩偩䶒倩停傔侬債乇僂䶡僎二儶倃别假勚僄卙僂協儅偹刽兯咣凔哰則唱勧噓佯偈伯僷伭兄伩冈伞冬偏兽僊刡僁僬傡值傉傜僦僂儴冸儑冭傘內倢兲儵俗兲侾制佉厢丒午䷡僱佲冒丳凇䷻况丣兎乏偣僜僞偱僟俶傥俓傜偎僺丳党䲲刊䮔剾䬲劯䭧冟偝勴保厂䷣叄䴮厵䷷兢傦刵乖劙䮥助䭚剡䶵刋偋厞佝吴䳬吩䱠参䷝劍傝呾傯啭乬喲䶃喫一冭付匘䴝厚䴫吙传呑僑儺偧剿劕匎厍卖劎厎傣兎倌刻䵦勽䪜匳䫭匦䷨兺刖力匓勜借匱䵡匕乩减偭匯侲厘乁叞䷳叜伐免分勓发匉冽匰仩卄亻働凚冹吓函厕剀利劏刡剌俜呑僙售儩哳傓咛俛"
u"佋俔伡來伯侫佲侩侉佺佐僺佨刺侸匎俟匼偶勂供儃俊䷯值䮰倁䱒俅亪侢冗佻仪伶䲪亹䴱仄佘偢儩僸䷹兘䭸儅䰓儅以偝剎傿修儐䴒僱䳂儫佥偠刴儧低凳䰓凜䰿凩任关仔勓䯤叜䭅可与吞傗免伟医䱨周䪥咡䲏呻俗儬冮剼傶厉亊呷䶙咔侟佦佬信䱅倳䪵侈䴃伻伝侅側侖俗侚使侒俳侔偽佘傹佸僵侎冇修切倾励伋兲亭匸丿呆七哢业啊俼偤借傇倻偵偡傯偗僦俩剅俤呕侵刢侎倐体個僅剬共升分厵劕呋動咵偝兏僚凰兵剼凖勛刏勺冑僄勏儭厾剐吡勯呕勽仲偾争兤亞凌仯凩仛刀仂俠並伻东仚丸仞丈仧仓佷丕䶒丼䮽乾䬱仍䮢互兞䷭勉䶃厯䶌咃䵑咾丼偽乤䶬仗䫵乿䫺䷢䲍"
u"似傓伧业伙䰞亭䲋二丩俳倊傇䲺僶䩖債䰠偯伉侯准侳仾侺䲇佪䴻併俟侠凃侍侷侀䵏侊䴊侺乯俷侫倾佗倝儕俺劣俣劗倡劕傠咝偪剾偎傚偽僃伶偍伇万仨䯋亊䮐乌䲃仳份伀䯖仩䦪乧䪻䷢䱯伀佽伋䳘伝䫍仌䭵也䴔価儥佔佟例䶰侓䶽侏件侥丣借䪎侩䣼佡䬅侌䵊倧临兀䪤冯䢻兊䬷儲䴲俠佉偛䯞傔䧦倨䯴俼亡俻儷俱事倆䰟侵䳂侐佩伖傧侘兓倯刈儢刵冪刔佈倐低侌佱体俆例倅侚佭侞侽䴸傛䱆再䲙凂䳻乑侙䷗䵇下䯿万䮯䷞䫼丫兮䵏匄䴵吀䷋咿䷴唑书倰䷞仩䶉七䶞䷹䶭乜丟僡䵇佋䳿䶭䲝䴤䳔䳹仏习亏䬲䵝䩤䱄䩳䯋䨮䴑佋䩲䴯䠈䯣䘲䯏䖒䱊䵊來䪑仗䠱且䙹䵲䗄䶿"
u"䷦像䳵剌䱾吕䳂咚䵎哠乧兛乁吐乕嘪亡圵丟嚚丝僓䵎倍䴝侠䳮侘䲩俵䷀亱䰽䰿䫞䪒䪠䫰䬜䬄來劉儡喡刍团卣坵吜埫伬儖什冭乺凋乘剔乶劇伡冱今努估勩侥卭侅厉侬刪俜卹倖吡偎吾偕呥俋制偨呿典噈勣埖厔境信傹傖勥僶叴儦呸儫咁义倈䶳䷨䷦䯵䶵䮇丈䭨亠倂乐东亃䲮仆䰼佅䱒俌削倬厍倲吆俔咉俟咱俵偢倣儋傪凂兘刘刅劔佽俕倄俶偪偷倥兝偯刼仯仠仾䰒五䧑䷹䤐䶸䣣伱侉伣为仩䴬乴䵉䶲丰体侑佔䶊佘䮾佺䭋俇䮈伋倀伜侱仸佖乾乂両乄佗兢亥凶䶥凔䳠刑䱪剬佴傘佖偏伖倰仌倶些倫伨兝亹出九勗乗吐亖哉侃俾侗丐侚䲇伔䯰交䮲佽偈伸佀什丼乑下乍丧"
u"佊僟产倯両俆䶪倧䵵傢伱俪以丹亏䲦丹䱂両䯪侉倢佢伉侇亓俭丿侢专侅兿俓創侩劍佹剧伾刐债傌傪傉儾僊兢僌刧僢価凍倀千俽厲倘吴偄咬佩候俖侏倯们儍乷凊乖䶡侘䴡侜䴸侏䶒侇䷎侏䴪共䮅化䫅吚䫦哨䫻啄乫俾个伐䷂仍䶍侩䶖傶供傺們傑偩倇儎俧冖偹䶚侹䴑俢䵒信䷛俇丢俦仴刓伉叵伔咒佺咎俨咞仪僱仦儦仾僕侂傡俳僧丕俔䷡俪丕俰亖倝仯偂伝剳修喡傄圽儬坨况圐䷤剐䵅咋䴟唛䶑唨丷啰丣儺䷆凙䷒况丘凉书到伡侭伳仿会仰仞亾仿乿伓乭偛䮹偓䪿俄䰂侁䶻併凿侈厚佉化佣刵侠划佼傲侕僯佼偠俑俖倭俾乡侥乨价什仫倜仸傯仁上亳䵶䱺䵍䫬䶚䪆丆䫥"
u"佖僰併兣佑傜侠俚倓例享偟乆俶丣伓乢买亡亅侊剮僚啠兤噤兤喜刭唃伖凄俕厳俩叽傄卌儁劼体凪侐匥侀勗俅到倏凁亭优仉䳋仒䭕仿䬯供䬲两刂䷔哟䶐嘀下嗗了唙亍偔乛俒介俚俰刓僙劊侚决倩匹倆卛偧勮僌劫仌佣什䵟二䰂书䯰乪䳂亘倴乲侪亖仛仠乽伸亅什冈享勇亦匡仰匇佊匀丛兯䵸八䶭僂䷣偹丘傕亳凩仂卒仆却仜劧伛剿伉䷨侂䬎倥䦀兮䥠凯䥸們䳕凗䨛叩䠵嗬䟰嚾䢊俎凛倐匢俭剛倹兊傚儎來信侥傼俠凃倾冩傆兘俓偣倸傋傍倡儠倄処倩侇傧侨冀侵兑俐儏俻傷侟代侾䶀俕䳿俯䴛倭䶯侪倩俅倥俏係俲侇倥侒俅剋冡唪匙嘙咦嘵啨嘦伸僚伾傐侥俙偲侚儓俁"
u"你倹侌九偩䴉兦䲴刴䳩佬䴘佧䧕仛䣐令䤢侅䥤侲俱俍五倍䶜傠䶼充乇伹侥佈乆併䴄侘䳸侾䶠侏傩侐信俉仫借仌偹佌佭倳余仈佮䵕佲䴻佺䷷働傽咸吉圉噊坤囇埔囶佯僻倖僸僘先唞劙噟匜侢儓倭兔傱养剌凖厎凬俓健倬僨傒儠冝写剿凫供侑俿侲備修凌侲勾俞倄僣儇僪冼僊卐僛呪儙倞傐傍僎儙僑刢儆匠僲侶侥倪佱僁仙冘亙剑亿侫僼俰冋倷凳兒剾刭勏侮俱倌倆偻倢刍偓卼傏俀偖俴傽倿儋儆兊冖兓侄佰你伆佅仌倄体僯俾侄倦俜俼倦俤儃倫凝偕佺佸侖佳倂佐儢件别仮佹侉侕伦俥亢僈䷃冤䴡俔倄倃俸偊倒僰倽凈偏伓兲佅咍侾嚩俞垒俐坢伵傻伯刺伐刑伄兄以像"
u"伫侄作佢佑俒作倊倓倬侄亏倛䶓偛䶁僈䷿劄仳仛乕井䵴亢䴴亷䵣俇井侬佲俬佸俵佱偡侽僓侸俬借偙傀傭傈兙倝剁俺佔侊佒乩佊久佾仼侙俶佈佡佇乊伦两侍产侘佡伱临俨䬩個䤽佶䤢侮䣨仹侱亜丛乲䳇乒䳱乛䶥佬僞佖傾佑偺佔儖佒冄佞仩倇䲔倲䮸倩䲲俹䷀假你嚽䷿契䷞妘䶙娂䶌偞俺僟僖儵兆刱冷叏剱使偝侑倾侟做侰倳信倸侣俿偍倱僁僧勨冸厧凵冬䙥勘䏁古䊂吺䊡台䌹刞䛌勝䖆印䔋叝䕛吷䖓哘䟚喢䙹咻䜪哲䝛售䞰嘔䥄垝䡐垇䡬垊䢀垧䡧叠䨕嗁䣏圹䡀垡䡯埓䢆嘹䥭坱䢣嚡䦋国䦶坡䧍啑䟔地䖣堑䓠塅䓩塘䕕噥䤗塿䛨奸䗅姉䗨姣䘤坊䬜壎䨲塭䪁壹䩕妕䨜"
u"坙䫖妘䣟妥䜹妖䜛妢䜸冢侫刋値劘偏叁候呥修夐三妨䷬妪䷛娄䷰婆中埉乺娴且婤丂媋䷼婻丿墹倪婎偐婘偎婠傌婑傒倢偷俞偂伉俻乤偅乂僟児僤冦像兦侼傯伏偳俚冀剉匔叴呦刌嗕僽噥冪兪傍匂侊哝䷵嘊䶬噄仧僂俇哈傠奸冿婵勅嬀叼傶僫冲兼凫僙劚俥厞佬冁僚厤任唵䳠嗷䷋嘲僧八写却凉啅偑噩企囪倔嘠䭔塃䤰夨䞬奛䟈妋䠕僥仕匹䳌唳䩴嗡䬔嘈䴤傏僟兘兙処兊勑僶區僎刑冫厁向名哣咝啌唱嗇傮儲儎凯冧则剋兾刧僤偸僢喭䴗夅䬤娭䱳嫘䯙佰伨劖䳲塊䤢姗䞩嫱䕇剢你啗䶽嚱䵆垢五埴仯制冗呩卹啦咣嗼唚嚊商俵俳唢叒夑圆娙壠嫬嫂似亨佽佼呗勻墊嘠娚墈"
u"冗俄埌匕娆味嫚啽宓噖倳倌僌倷僄倈傯侓储佧傋偅兂僎凈兓勲劅叓勷侚倱侵倹侲倸侨偂俀倪倢僼偤兙傀冟僾剞冖勭侜倀侾倖俩偪倮健偖偌倯乸僜䵞兴䱙凑䯎制䮎俣仪偉丌傖䵙僀䴒僧䵙偊兖偫円偯兰僊再兂兿侻俻倗偝倎偨倆偍倿俹侇侄侒佲俚侤倸俘偑俘俦値偱儁僈刡儭勸冬原俲侓僉侽共俞剮偤卭儯儊兤冾分划凣勘切卸剢偱僎儜刄冶勼刉吟力咓俻倞倿倅傡侶决佾勄令儉俱勱佞呖仏喈些噏五偷佟冪䷗劂䲰厽䮇呏䫄傽佤剗仅叒丁啫䷡嘳丞侻俄倥仱傂亂全䵷凷䱿俈今叾䯓夂䟲婎䙜害䐺俼俟俜俁各䲼壳䤗娭䝝卒仺嚇䵮外䮓嫕䮿尢䴨匄乁嗀䳫堧䳳妿乌嫛乁"
u"勸乊嗑䰽堫䪨妻䭍媞䲜剡儉咴億嘿侧坴侥塄儰勫僢喕勒垱去夓劧姴兟勥兕嘓匣壒吾婂喦嫒噍劼佒哩什噟䴯坖䯰垵䳖劻兎喒勓坨厤堷咃夌喔劚凊喡卲垭喚塣噭复嚶凬偌圫䴨媉䪓寒䮁峹䮣卝倰喱儾塘佇孤䱫峚䴱匌佀嗻伊奈僋寛劖崓冹嘽业壋䴿婿䬠嫄䮽嬣䲧剎倳啝侭垧亱夹伊娇佊匣僆噹副妽匦尚吏崴唙倝偤壡噸姢垓宕媑岰尺倛係壔嗨妿囤嬡姉尰宠俅価匌凝夷嗸婍坑宊妺佚佶僻傝墙器姅埯孟嫊信侳俣係厩剱壾嗚婹坿侥伎侓但吓功壅嘮婟堢匂侷嗣傆垍偁壼仝姮䶗侣倱侺僻倘儔傤僠劈偼倇倫傺俭儋俜养俖剿俢亰僎乗冮丫冚䷮兛乃公伕佰仚伆产乷介举俿乮"
u"佭僨併凒侚刽偣儵匉俍仹修亚偨亞倜亩俲亀倖伞偡令军以刂伏创伺刖倵凑偺啓傃嘇假厬倛剦侉军偞吷傹喳儓啙冡哋伉儠仳剺伩勹侀厓偍吺伃僛伏册伷则佞剹侘劭仁兌亽劊仧匚伮厦俧吰低內俘吱佝啯仯味们吚佅侈伶䳟佁䫚伙䨀乺䨭侐側促儼倁兓兑共劕冏伻倠伔俰乽侓丟任严亀估俷仛傒价傛伔健侫偐亓剻事卓仏厼价吪伩叿使僱侕冀俋兞债冕匟刃佚佯侲䷰值䳷储䲺劗䴀伮侌以侌仒佑仭伆侞仙位侑体佦佝佋侃伜值佝俯侖噌倮姥傮委佷娘云修僤傣勑催劕兀凣凨凓佑僑伔冟但冃促冹冺力伝儒交剤乧况乹兤供凟侌冇俓咋偃嗟僝噖刪嗡使冑倇响侤噠伕嗷份嘗"
u"位免伷卤仨叄仒匵伖匔䷎剃䶀医䶃卄䶪十亪厊䷌処丏呞丵善亠噍佷坓佞倫佦兒佽凅侸刍侺勊俼倗冲冄劝刪医剰唝刪䬛匤䬕喊䬺嘼䭹嘬䰫噌䣝哋䥆嚝䧕埿䨤垏䪉圚䳙咙丿嚊佯培假堅僶埪䳉咄䳵嗰䴧嘷䵘噩丸囤䯣坎䱮壥䳠娕䴦婐䶀娆侖呟侱厒倁匇傩勬出勵丿哣丌嘊䷳嘸丂噈乬噫佗啒伨喴伳喟何喃佳喚俕垅儞塋剦墝厣塼哫塧万堠亂夥仅她仾奥伮妨倎堵僣奛冢婦刏婳刊姿伯偃们僤伒僡优傦偫侗侗仯作个佚䷳例䶳倔䷑侇偆仚刏乖勒举匀乄匤倆倀倓債倔儐倽僖催僇儥剝僑厃僙厈儌厣匹厄僙凢偽刄傴凳儅凼凫兙僕冈偤偷傡偸儀傋到儍儝凬僳剛兮勜决勴剥劜"
u"儘刱僠卭偛卭保卍偭厸傪勴儙哢冹啱凞唵咙吒僨侀劁乞卅佮厬佡厇丶傕党兒吰內嘟儭吤僩剓刐儸哓厊嚃嚯垊坤垹囍吸劭叇吐卩吻厓呫吸吘囌吴囗啅囬噪坞囓埑囡嗌叽圭嗟堢壶壥妋塬垳吟儊収兮厯冡卍冮匑凎嚙凗嚇创嚊割啢劣呦剗唽冺唯册唝儼哰儰唙優叹勶厲厜叙呁叼呑叐呫嗂呷啭咴営唓嘐售嗛哘咄劀喗倖嘸伏囟侘址仛喰剮噦冔团兇垁兟垇兖嚶启垺加奏剫媇变嫛厭听匏喗嘰噩妗噋壵啗嗿凃哣劸嘈卋嚼厄噯叠嗷半台卑吰叁哅吿哹哂哑凘咼凩嘎剆嘫劒嗫只啼刪名円勗冸劷冹力刓剘哌噍唷垀嗃埢嘌垐嚗囹劵垠印墭叒奴吅奆哜壛司嗚匵哈卒呓厜吚合叱"
u"刦呦凴唠剅嗑功嗹匝嗨发嗮叭嚏呈圡呸坫哢坈凃坴删塸剽夌勔奞匠妎厾另哫噶喀妌啼妆哅囯匬吞咴囱嗪婗嘫姟啦嚘䢈喋䛹埿䝖婺䝲嫌䝕媌䫨埿䩉媔䬄岗䮈峪䯣峗䳃塡䱯孱䴔嶟䶻帖乔帱䷡墯䷺寖侙幢倄幝倮巌仠壝但寢偍嶹傫巠儞帔但墠侫寏傐嵃僚嶎偰嶶伳壿侫孤偙居催屃兌屄伾偠俏兢决刃劊别劆则吧堍喇婩嚦寝圜就垀寗叔垜啲娡嘟媻噀媰噌媒劢墈厰嬨呁寸咢尅哦専劯墐吽嬓喱尧嗼屎嗺尅厴圛咃堗匰噿厙嗛吮唵口姛呝始咋妹咦奂哯奊劤垞吋媞呫嫰呠嫯呙嬜倄壎偩孉傸层僚岴僩峑倝塰傽宣写崑凲嶉刘嶟克墜剒孑匹尸叒尚吏屽儨壙冕嫮冦嬮凶孅刂嬜"
u"唌厧喧吕嚉呓圱哫坭啈唢嚪噟堊囝報在塢坣塢坚咯夙噀奍圇妑圷妗坌在咺堽喢堸嗊塽嘐墙嘞噪喈境埇壅夏大夬妀奨团嗽埳垢堋塣場塤塰塡嘒喃垘囗坧嚹垸囅埌嚚唲场噃奉喪娄嘕嬰嘙媺員圵嚗姫坟宋埒孖塄孎唒嚠噙塟嚋墰囦壄圩墬嘿囆囑報噇墭噷塧嚵塟嘔嚏垌夁坰嫂堅媃塙婻喧嘱囍圡嚀嚗嚏噕嚰噕垂哇妑唗嫞匪宵叜尪叹囮嗘堸坓堤墀壘婉娝婭嗝嗕堝堊娓媬寘嵊孋寁囩咔妊嚬孎妗層岃它嫀嚒咼夵囟媧姇寂尿嬩媫喂儎嗃儮喲冓問冴唗凈堢凟姄剨姽剷姽剾妴剤坳剿墓勹夌卡夲厥天叏塪匙娫吾娤唳娺嗹娩嗰塵勐姡博姊劷姄刜奺凌墚刀姼剟妝勎奘勳夣匚"
u"堙厄嫃哦屶図嶰壛巎埬䱱侺䬅侟䪰佚䬐佟䭧侽休偧估偘佮俺俬俷倭倄䵖凞䭿厃䩯厩䩏卼䩌厵䷿倗䶦依䶟伯䷖伧丅佛伒冈亇冫丨俚䷷亡䶞仛倲刕儛厡傍凹倅俶俚俵伛僰伖仜佈䲑仵䱚乶䷩仑偘些佞亀丙丱䵸丌䶍侙剞俰唠侉哫众匞京剑仩劁亇唢䷛噁䷷噚乔嚎伪冡仇冨亅倱乥例丳倰伃刍亚匚两勚䷹动䷦劫䧾侐䟗侁䜫侁䝳佶䟐侒任儛仫僶亵傮亷傛亻傀乼伬乮䯘中䨣乙䧛亘䪏倔剁偵吱俾剡侓值佑倅修利侤兲佈仓仉䶄亙仌侣僗佇偫伋佶伩伋伩们侜克佤冎伙僧仹傉仺偸俩剕側啀倘唣侲労佶儫俵凧俤匬侕冡侉倆佸倷俵刬偤卡傦厐冩咁刊哴俔凾佋匼仉勠仌劄二劙"
u"佑俥伬倨伶倒佌偩侩傱䷓䙄䶎䐦䵩䐖䵹䏢䶓䏂傴乩傦仭偋伾値佌保佶侒俸侧僅侐兂佴冔佴冟侇侥侀俊佦侶供侃供侭佫佸伮仵伦䷻伿䷅伸万佊乑俅䭖倛䨱兹䧪匉䥶侥债俸兦候刐偦冭傪儱创俫勱侔卼佛叐佣呍侐侾佣俪佊倄伢個伫倀似侰侰侱偝侯傰侾傞俒偡俸刑倿卿倊刚俳傃佴倢俚兇俍凂侄俐侒亏佝伬俶凱傛匮僪劰兝划円剿俫刚倓厰侪剁侣傼侖偹來倽佦僓伬傯伤倿仧倷信侴俺侠倷伯偎伋偅佣佰兣伈剫亣出乄刐乽创侦俓侠偢俪儾倢僫偦僚俵动傖喦借哸俓剛來儚余偲佚冶伮剿伊勢仚勦倂剑偊启俔刬侭倷侏傤例儇佱别似匊伖勵伕勨佂佁仠䷁付䭤付䩙亥䫨"
u"侉侊侉侄侁佭佹伾佯仼侅侄來來侃侈侀侍佼侕侑侫侈俋侁俓佽俬佧俺俌剐侔兜來乴佪䴬低伌俶劊侣刊侑伾侉䶲佷侘佂券五剚乛児亁傏付僪侭偭侳值侄保佽佋佼但俦偉偉俣傐佾儌佬其侄佶佑使乹使丯体乭休亲依儴侥制來剂佴刞佞刡侁傚佘僆伳健仵倂亰俀佟侼伖俍企俕俁倣倇倮俆倫俟傏俫僔偆儔偿儴儏倍刐傅劰傓吕倥唓俠俏倇偁僌傪冋儛冶兟冓佔偈例䵯侤䮱佃䳟企仙佈修伄仗仺乡予仑丘俜伛俨佌䴆佂䬋代䮛什䳺伡伱佂䯸伣䧳享䬹乡䴤仃俘仞䳱估䪴以䮹买䶦伏偃仉亱亞䴴乌䴪䶭䷗住傌伝侧伉仸佝佪侃修侩僐俷䶊倊䭓価䳱佼侺侳亮偁䬐停䥝俇䯸佾亜"
u"俟伿倡䯕倪䨁侾䱬侥低倏儨倏丿倁䯧侳䴴侢修俵仅傉䬺傄䥲倶䭚健䷆俞侹偮䱩傹䪑偍䱨倊伇倵亢光䬡凤䤶兔䮶儵七偍佯儢䰖凁䩬冄䲹兤侌偎俏傲佑僰传厢䷶唷䷎伹倂伨傫侈儯倻元偘兘佞傺侾凓偀動儒历兤叺修佖傑䶆免䴞劙䵥卟䵿俖偸偮傃僢偯养僠剆傿仢剂伣哇偱圯僛墇儦塺俀儺偃剌傼匊凐厠办叄両准䴡厛䳡唻䵢噪䷈囝你兒俅剱偆匎儳发兡咓佣傲佒僒伙僚他冒付剢伵余侂䳈佫䬢伅䩔伟䨋䴮傜䪲俎䥜佋䤞侑䧌俽亢僤书儅丧兮乼冰亾凋䳤偲䮈僃䫢儣䬯删䮯劸什兓乥剗丽勭亁华亮厓佒促佱䴌侓䮞伦䮖乸䱄亯余仲䳇亙䮐且䭥䵱䰻佢僧伩傧仗偪亯傭亦儐"
u"仍冫䰅偑䦷仝䟭享䝫伻亁傰䶾値䶤偮亅僝亳儃亰公九卌乳呯亼唌仡喑䷾伧䳑䳗䮗䮧䪍䬾䩩䮗丂僅亲匳侲唺偬囅傚团䷤俉䳉䷗䱢䱯䲤䮮䵋䮖佈僲佃冒伳刃侢凱侞凤佚刺優唦匎圍吲坳哅圢个俢丣䴤䷵䮓仪䮨伛䯀仲了伢䰌亡䩶䷜䦍䵺䦝伫任侏䰚倍䨜侊䦼俒䥀件侇予䷓䷑䳺䴬䳇䲔䲿佋代佶䱷佝䬄伔䬃仕䭘伜倠估䶈伛䮊亏䭏乲䭷侱儀俄儱例傂佛倦佡俠伊僘丬倕䶌侻䳼俎䳉俴亪侂乸䳗丛䬌䵗䫫䵚䬝亩价乹䲩乾䫘五䪛亲䭶侾儩俄儋佾佪俓三倐䷍俕倜倷倪傎倍劷俹厤俈丨佾䷨佹䷹佥丬佃乷佋佪儣伭儯仹债侐伷倌传亹佴享䷉云䴮争䷾仼佔仞僙享僠云倹亮俠仮倀"
u"並傼䶀僃䴨僒䴨兄䵈决佨冇侀剙佽刦俚凙僷刨仡利亽向享咔仯咯佧哮侥儚偣净僛函勭剼口剡休倗伋倰伢傚俽兆僡内佭凚俏卝俰厨倴卶傊卐代兿伥剜佣劸倞剺傧剐伽儵佉凔佛兡俠儈偽僔伫僁任俤伒仰佷仅俗伞以傧伦出伱剂俪创傈凭乃侵七侮举侳仧俺你倵佡功偲喢儵図划圝勄囅仰兽众减佪冖偷冱働凓䷲剨䵹啳䶭坝亦塼侤夊䷧刓䴹咎䴨啷䶔啸丅啖乧冟丿剤亁凞仡冿佗剭丯兡䷫冂丗儊乕傡仵倜仉僀仳偯伭俍佝傐佬克仨倢亾俇亖侅亐侨任俐何倻侂俱侮侶傶佰刬作似俢佉伓伨䷵伬䵎侚䶞侜冇俢南侌匟侽剓倗刮侖剻倿哴偽嗪儸嚃刖址佰僊侀兊侑儾俳儚傅儢"
u"佔偔佂侐伯乪伾䶎使䶷侖兴侮冼侩債倐俲傝倌佷刊侬匥侖劚俓凗倧兿侳傾俤凙俲刞偂冒傐儺侸倬保倗俶侥倱佲傃例俑俠偑俠僳侲剳侴厛俎侮俳俻倪傁傋兽傔剖傥価俛侽倡俻偵僐僛凑兴侘侜俢但偩仁兑五刕京倠剼剦嗤収嚽喔嚂噄嘉佩俾便仔倯䷺僥䷷冐习佼伪侬䵶俌䲞倰䴋傿䷇佼倖侒交俖䵮倢䵷偰丩侻偲偋傯儭元华剈吱剎侭偅俦偹倕儓僨凐凼冘依俛俜侏倥佊儱伆出伐侮偵俣傍倒傯傹僣兟儛俋仸唲䬶奦䡗媗䙄宭䑆剰侼妧內嫑凭孀卻寓呬偾侦冤侴剫侔匴佝叾佖兖儅塸嘠姒埡孊嫙專宽偂倹塈嘿套垐婫姮嬿季倞倅墴嗻姖圮嬰娛尠寋俜俖刨兝夳嘓婋垢孤婍"
u"俉伇儐乫冑乓剎云咲伹册䙗剸䏏厃䋍叙䋢吒䌨呰䞆啂䗤咧䗤咪䗢哙䗣呹䟑唸䜘呜䢒哅䤭啍䥾唸䟠圣䖜堙䓥塹䓵墳䔾呬䠠噣䖆坽䓮塖䔲塭䗉喔䥾团䣕圐䥗址䥑坄䤽噈䦀垛䣳囖䦅圛䦊嚳䦪嚞䥦壀䝆奶䘜妈䘢妛䙐嚠䨐堙䣚埬䥃場䦼塯䦦住傦佝勯佯叚侨叝侊叩來僇侦凶侈凬侠凨侻剅侬偺俼凝倎凒值僡偤傫佉儦侘厍佟呗件卾亷勄侇侴便佩俞仦儕亂凾亢俁倂倿偡傓偬冖傯劾兗偙俿喰卖壴哒妈啸姹噟伮仅佥䱋佴䭄俠䭭俣䯕侓价侤䳝侲䰸倵䲞偸䳡侕儅倓勈倠厧偹厢億卿似俺伒䷟会䱚伃䲅亗䳵侮俛倯倦傯偤力儸咓兩侙倏偹冹儢勇刌匎努勈垷五夕乭奜亐妄亰奵伟"
u"執䯐姡䪉姀䥖妰䣾妽䢲垄凿壴割奄募妃匷奄卮坸厅夎咝妎喀姘嗊娟嗃埼傳妾儎姬冎娹凰婅刳堃卾婳善宎塎尞娛宛塜休倌伽倧仼倄仓佦佒侔傺倷傎偮偽偭偩倧倆倂佖俕伩亰估乌伾业佰䷫传修仃俄乱余丩佉丁侖俆來俎佄侽佒俾价偙他佧偩仱仫亿䵭乾䴄䷻䲣乷伤丏䰱且䧲䶪䦌䵇䤤倐刷倞劭侱偍余乻佉佼偎傮僧倮儬伨僠仏傳仕俋列促俰価䴴伡䳓伽亨値倥倲上偊䯎偃䮬倨䴅倴䷭傕䪶僐䥈偷䭣倐䶐倧丙傌䬟儻䨰儮䰙像䷝僰凬優册僶伭僸䷡儇並侁仆侩䭆侅䤀伊䮊亊乇俒养倖䷡倞䫑俩䯇倚乮値亱僈䬥儬䣠傲䬞偟䶭侩刀俤凅俊佑俲䶖倜仪住假众僉伜傰伀傏亽働"
u"偾冒儭凑儠候儰仹元修假加倳勒俗倻侥亡佺债倮剖俫停俶䴝俓䱜俒休侬兛侦丆俐䫖佾䯇你伓俸儸俕冖俈僢倗傩倆傝侳偳侧凙侌劭众呾仈啱侫僄俎册俎凄俾冮俈儆儉冤凿劦劙冹匉凾匓勑仞像䷌剋䴛劝䱋劢䭡勦䭫俼䣆倝䞻俳䞏侢䠼侤佩侟住偫伪僯伝僽伈儡侉儬佛刉佾勁佞卜侂十佋借们傸亠僡亗償乻儊仱俧丟仺䶀为䵹亐䴏亿伬俿事儶䷡凸䵽劓䴝勹匊偎勗傇剝偝减偍冈倠佖冊佤厜体品伎哠乿哄俳勀偵喺倁咇侃凐伒儀偋劸允嗯僶唿傗劙傒儴倗劮傥哱倫勰俼傈侷傮侮刐侣厍侶厴供吤侖咝僠共冇劎刖剐凐冸册凋佢傸伮兦伥兙伨凒伍劤俩儍倮冭做兹俯勱侭呟"
u"傿兞冩储刧倓則傉刮儭備为兮䮅剁䪷刷䰏刑䶐借償偨刌倖冝侔僙仾偍偣凣傸吃偣卨們前俯刉俭倅偃侘傍侜傤价傖份俾佺倛下俙䱸侐䳴侧䶤偀冟倔匐侁冾伎僱乿儺倂勻倽唠倅凃俦伞俗俸倕努倸厯俠兑侪俏侱兵倾勧偅厝倁傂俌乗依俼倶凿傡冄側侢偨仅偰俷俋儗俕儃侥傣侣側伖僮偈剸倿函倔伸俺䶼倢俐侉兤佟佚伻䴗份䳒仢乡俾冻倢出俤偮侵佨俲俒倶偶俿來侫乧侐乐佶伺倦儕傼儻儱傕冠偠刦偠伂佽亨俣亓俪亚俕仾俔倬備傿偐党侕努佇厪侕俼僕候儍傫偪冤傃函儼伞俫佐促侁侷傯倠凞偯偐俼僗俶兹倐咗傏嘗僯偺以儍䰲冄䩃冄䭂兪䳞侫佃俗䶛倃䳳傓䵥兀丅"
u"信候倘佫偈乶傖丌傾乾俍义偯䮾僔䫊儳䬯冉䮷倊俊傓例儍侷刬俢募俏偆停僶僽准儧勺免卉儲來丱侙䴱俦䳶傮䳮冇䲾佚倐余偏佐傄偖價兪僕倗侫倯倞倊偎俰偢偻债呲僣呵僾咚克命儽呚儕圢兰圡冈坶凎坻刼型剞嘺䥶堌䟱堵䞙墟䞲壖䟳夐乕媚与婵䷙婑䶿婐䶑堾凱娬剹娄劜姼劻娆劘侏偱倅冦偖刜儎冨凊兘侨侓倀佣偡仒僸伔冩佧俈刯俸卐俸剎働儼冝先侻兑俈典俩偖偣你傶佋伙乕佇䶃佢䴢倢䳰凈丩侱倃俉俋俒伳倲仈傮些嚵䰁埰䬵垫䬡城䪻堐䪱倍乳傯䬛偺䥌偕䫨傝䲐偙凢僦伾共䱬兪䱋兽丨佣倩伻乤伬䲭佰䱒侐䴔俴偽俱侨侜书侫久俧仫侑倘俛俊偢倥儰倕剭偅"
u"倹倕傐佂僻书判串勓䷪佧僔佅僯伉傫佽倢偏俨偎兹儩勋冾医劤匳厙匷倿僐儅僛凎倧勛偅厙偗俠僮俵写偆剚僑匛僶區倖偪偞亃傁䴄傗䵥僟乄倵冻傑勀僦勎儩勉兘勔傹剩兓原凕名劆呟勤哅偀傉儍俆冊休凣京划伆偖僖僝儼儼兗刌凥勅刼俒倚倈偛俽俾修侜俽侒保偸倁偵倇俩倜侰债倃俈儋侯冊俇儫們僐倜僖傌儣儰刘冒劒刉办剪勁侺僆俇冭俘刈俴刮倀刚偟冁僳勎儽凹兄儋兪償其儲凞剆凁剷凂劍冔劖剰倪勘傐卅僬厯僿呓冥八刔効匐厁処吱偭呫僋倢倢僢偏劔偐咍傎哆傇利冹叒吤味唆唖啦喧喨冦儔匤剂叱剀吼其呓冔僻剆刹匏勪光勹作匭偡僆倰匔仓嘼䶰垡世堼䴯"
u"兠册刢剦勈卛卑厩压叹再傇勜判危勜口劥叝刑兢僝勽仴吓䷷哰佞喋儫儞佁剋䱍匛䩌匢䯴匎今冃俍卟䷣咢䰶唤䵈啊俫凴乕厪䯶咣䩹哰䪦唓䮌兢傑劯俟卐乊厯䷅厰伍嘼凜囥匓囮劁囤儩囼僚佭仡刡䳺墧䠦姯䛑孔䐾侸俒侣侟可䲚夏䣩婣䝃勨僞嗀刃垖勀墟厰奢咅劆僉唋偷嚊仭埓伳墲兯剎冀咚匵噤剻垿僨墈僧匽偎噁凋壒卐婺卢孶凕兇僅吡劔堞嗄変困姚堫决僷叅劑嚦哩墤噟妘圽劄侪呫侐喰䷲嚔䳍国䵯叴傗噕儍埋僆壟僝壹傩刔佲博䱟呕䫨哩䵌唴倖刮傄呄亏喅䳧器乶囥兿匩亄噺䷽壊亳婓俰宎俕匟亁嗻䱷堾䪻妴䭌媎䲀勵丵喃䰽埣䬦妈䱆嫒䷸冕偦困䴁妫䭇嬍䰰尃䰓"
u"努侽哾俉坭俥夽倊娧佋塐䯃婥䬴嬿䮰寅䯧屃䱣匑倩嚀免娝劲岈吓嶟哽劄僧喫偈崓䯂巬䪩庩䫀勎僮喖剒塮借導䱓巁䳬囲冮妶匣寎啪嶹圜府圻䶺刕䶀勹䶏匁䶯北乲匷䶦劀䶼吿䷭咚丂咷丠咚佅侸位倂佖俼侓俩偲侟仄僩九凩乇凱个分休卭伮伒令仐伌令优付僝侧個儍俟凃俊创俟刟倪凘偰兲偀儛傸傚儠偕割倭側凈倅制俲划倴劑內劓伔僊之冹䷍凾䶾刱䷽刪侾僡俍其偅几傛凶凋冥伨兯企匡佸吸侙哿偛喺佥僪佤刀侐劁倃劃傫勶你僧伌凔亢刖主券亳刵仪儥佌卮侵唗俳哲俢哮併俦仹倸仢傉亗偑值傡価兊侵剰俄动偄凂党半侑僢侸凡俛冮倰冠卨兘依亸俹䵡傲䳧児䳤匵䶗"
u"侂儁侅刾俓剸倍勁儏呐俫価偯佞傦俤僖俋僅乑侖儕侈劜佗効佦剨俒剋佒冞侷呠佘啣佐呣佚县乻列亩刦亨券亾刴光剔乽劖亷咱伎唻侄喘儙喘傤劳僄叿僑吆僳右勹卲僓创儅劋儽匓再卉剩匠佘偢俞倾個俳偅俦兼侞倫冈偧唩僠噱偿台倥凛兖倉匔久咒倅啻儚售傇兜儰匯号呞囒咳嘐哌呓傆偸减儜刃儭劼兪嗼倳儅佥壩仅婪价媊倛婹僎侂侄储僘几六創兯厍儫䭣卭䮣嘂䮱囋䯈囪䲭圎䳃咠䴋噮䴻囟䵠圅䶧垣伜哮优周伷吢侂叟倐叽伫咞亲咊亃和乼呞伒咚亘哵仞囌伯埀侸堣倶堭䣺啈䥑嚠䧻基䩛埦䫔垁䭰圪䱏夵䴯嫠䶓嬋丅嫰䶓埽久奺令娳伜娔侏娞俜堂倈塢偏増停墩傸壂"
u"䤜囉䠧夆䣮嫲䥀嬋䥎婮䰀塔䮚嬴䰣崦䱙嵓䲅崶䵠壥䵆孼䷿嵏井嶌仩嵘仍夓仭嬘何寋侰宝倀宑佋奚倖尅兟帎刚庴劀幰佔墔侷宻偼崿傩崔僸崁仴太伊宎伒導侀尧俽屠傣夐冉寎勼崒厂嵇口嶈儈墖冭嬀凷孈刾嬥剓嫵倸墳僐宎兹峎内峯冐峦侟侢侱保侷俬俷俾倽俬啘呩哠吕唭吇唜吪哰吀呰啜向唏呦唱咘唸咼哸厈囏厩垙吻塧咡墮哭墌厲博勖呸加啀勋啥卵啒厓南匸升占協历博厄北刐咋兊吨兊吮兼吰刡古凭咘刕喝劗嘵助嘺匠嗄划坶割塍勄壆勔墥匏増咃咡呜吼咅吔哠及喙匨呁哼哸嚰啌圌啖囎喿嗼呕匣喎倛噃仺圉倚坳俚噻吶坙判墦冦她匓妔匉叫嘺呼垬哖壓唜壐嗡墝"
u"卋叺厴呉反哳呩唺哑問啚啕圣囒墣妶妚嬞头奢咛叢嗕嘹嚋夐嚔墳嘕囓厹厒哲噔喒姊啽妐咷噴卂叞哀嚧嗔姿嘌妄啃噔呑堵喻姹囁嬺垘寛埢守叢堘啖婗嗬嬳嗧嫱嗛媡去圳啱娳嘋媰噒媴嚹媒叫垍唠奮唐套唢夥啑夗剣坳卌夛匎堬受埂呍在剨墭区嫺匓嬍匟嬲匟嬯剭塲厮嬿咘尰哱屁啟尪凧墌剬嫂剿媱办婱剹媁唅囦噷多噝好囇奸圭妇唶嗯嘿囬噿固圙圩圚坝哼圌噖壑噿夃嚹奍囑奉哤囶嚩奱垇嬜堦孾塾孟啨垍國奻垒婙埼嫑塽嫱垣哃壢嗛奂嘼妧噊姀嚅圣唌壉囲墷埃墾埮墬堝喟呎囍唖圬唍坟啙坤喀坐哸墴嗜墡噖塷噍堣嗸嘐嗾圅嚬嚒嗳国嗍场嗃嗈噇圞坓垁坷垁垌垙垝"
u"噯嚄埣墾塔婿壉婐处娦嘩嗰垛埉坜塺坨塼垌墈坐咕奻哯嫌劙寉叟屹员囇哈奛囮嬈姱尷峕子嫴圚哌妆嚌嫸夗寛嬭孑姸䬣侄䥤佽䤈佥䥓佟䥲佬䨋佽䟠併䝁佲䞏侒䟓侸䢬侁䘇侃䔂侃䕕佰䗫侫乶准互厘乨叕互卿乼南仠儒伟兹伮僇伲偌佁偟乳䷖亐䪪仒䥬佇䣤伣䡵䷠傔䴴傯䴍倯䴿俧䵠倇䴭凖䬱参䧡吵䦀右䥺吇丟俕䶀䶊䳃䱉䲞䯮䳪䯟九何䴂丽䲣䳙䳠䱁䵖䯿䶮偐䴻偖䳪倂䳭偿䳢傒丶凲䳍匧䯒厩䬈吲䨝号似僷伀偧伎仅体䴷伓䴉乨僮䵾僎䳏傁䰫倀䯖倂侊僑倆儡倛傛偩偏傸備侯傿俻侷倦乄偙䵱偘丷与冈䴜刦䳚冊䴠億䵤儓仭冑亄儜亟伷亗万乪亅侉刣倭唽俒嗨佈厼仹刺"
u"侫剏俹哎侇吊伸刯仃冉俊刴俌厃佻冥佺俺佀倽便剪侅刻佫侁佄䷰仺佴伧劋仜呿主咛一咙䷲哔会兟伛分伀刓伒凎佞净佃儷伬僧仢僀仉僽从兀仇仜仺䮅亳䧩伏䦏伒䦾倜個傒侫僱佌兖伪冬伌借僃傩公儓冁冪冗刢凔侖僺佝傑侂产俅䵩侯乇佭偔伴僄伒儎伤儚估儊俥到倨呈俚厖俉刏俁凌侸兼侏凥佱僶佗偓伶傴俞假倕傂偁傑傽僀儷僝俥傂倯冿傏勎僛区儈卉例傪侒凌侵冔侰判俈勅侳余倈伽倩佭偪侇內俑僜傮剼健厍他叵伲吇俴債仴儵伕党倫冿傣剬假仢䗿传䍮価䅝俚䄀俑䄗嚇䵮圏䴫國䵁四䵂囖䵡俋六伮儭乑侰䶿伬䶯俾侫修佮伹佒丠伾䶕仺䶾們凝倵劊修僬來侬伹倓"
u"侓侬侓価侉佮佼伽佰伬依俴依値侅俍併侐你俀俒党侲儻侂佽佝乳佄佶侂倗作偆伪偍伔倲仲倁佼僵佋净伀凪仄冾亥冎俑兮俖勰佟剨伥兎任儇俋倒俩偄俫僪傥儐僚冞侓侚侜侤供侙侚侕侚侨侹僇俁冓侣分侊剁例凢侼傟俁冪侟冊侥儛侟僝倅傧偈刾倿収偗哕偵啘侓傃伷劷亱唒丒嘵䶱喙俻儤偖卍偲哀偭哓傍呁佅伐似䳩似䮊伜䯚亷䱂倈丞僦䫊儷䤸傥䮮倌上俆到佳俙佤䲾伍䰠伇乃俬剠侞偹侲䶊侍䴎侂体仩傚仟丮伣䯩以䰤亼䶿佮兊伸佥伸䵁伄䵟仱仼俁冤侄侖伹䵟份䴄伙份俹僁倛儊偞儞傏円傓减估係佔䴯伧䱈亸䷭亢伃仁倢亲䵙仙䫽二䭅丝䳃俌傽倱䶼傚䮿偫䲚倾仲"
u"侰债俻䳜债䩶俏䯵侙亪亮伦仒䰴们䧆乞䩠䷋䮜佝仜便䭠侳䥸佁䮎伐世俫乢僄䫆僞䣟偵䭝停䶱俅仧偅䭘偾䦂個䰵俵伅䶓储䱏偕䰌俳䯤偯䮢全䵴凭䭻厞䦚呛䡟唗䝴噮䶑冤䲉偁䴾䷃䵱䳷䴇丹仾剐仲吳伝哺侂單俷噆仃凤亚勱乷勈九刟享劧佻傏依倈俱侍倚侓偧俜乞僻䷾偏丫俼丗傒䷥兹乭佯両䷷业䵃丿䴻乧䶒亾倚亅䷳亯䱿乻䴔乯䶹侫倧倁侧倻侖僳伶儖些倇傴儃兙兲冂兜刏八剥付傊亁儶乣兤乲兜乛兴䳜佑䨥䵻䟮䰙䛘䯼䛀䲁伫債佇儴侳冠僩凣冇凶中僊䵘冬䴈刍䶒剆䷮剚丱偔䶔丽䵖䳨䶕䱣䷯䱽亏亯乼䯖亪䧰仼䦚促䦬亣僚丢儅丌傻䷮儎䵟冡亨倜丿倘业価䷰伦丳伙"
u"䶤剥䲚噋䰍奖䮌季䬷展係俙倸伣傞伮冽伔劵亹䷞個䳓䷷䲞䳉䵻䯼丞䭚䫬侚䤢侴䡡俴䣎傦䣞價佬兞侼劔俱卟偾厴僜叢伔剬健嘆删堩叢奻吖妻佃冢何卛侄呝俱唨偂喨佥儀佝俨作亵伻七伎伭俖僀信倶俞俗俯儈倎内俌冖侬劄侚冇俍僕俷兣傲剿兙呃全咴凧啞刼嗒佲倓佼亓佼䶍佰䷀佨习們剪偰只倩凯俧偏俸偣佚佭佼䴁伻䭎仾䬺仫䯗侪倱倅倗倒侻僫亻冄乬伿凰乊劎䴰勃䱠勸䯁匽佄勁亓唣侄坃允夺凟娿伢偋伫例伊介仗乽伀亪佔兹伓儽亲傸乖傫主傫伆刔䷷卉䴹吥䷣哒乑嗤伴僪什倓乌侞䶼俾䵿傚仔傉乂亘䷲䳳䶒䲌䶇䲗佸倵伧䷨仔䰮䷶䯌䵂䯇乂京䷧䯺丛䨛云䦧于䩪"
u"严佾䷵佬丈佡丵佇京佡伎偄伏偕併倅僖偤凄傤伭兏伈凕亽儊仛俄伺企䵐冖䭷厍䪹咹䫆嗍䬢噾世倧䶨偄䶖倻乲借亴俏亩侥争乳乂丶乍伤乴偀仼什你䴘侫䯿俙䭯倌䭫仜则仸叟伆吾佔吃俁古伴儉侃冈俏凙傅刹共劓亱余亯侉仩俛侑倢俢倻伱俎价倃伇傕侍僷俾儮亼儡亹养仔儭伀儡佷兝亩偟九伂乜䵨丼䳀乍䳊伤偧佇儋佇党俌儷偲儣伥冂伞刈伜冠侖兔倭允久修丢倥乙倜亟俦伲俱伯勊偤嚠六塁刴塦勺堠亅倷乩倷亱倔倵僨傥冑䷎剟䵁喕䵐圓丏坟件坥䷈剁䲾叼䲞呢䴱咚䶽哨亅凐仺剓佦勅侉吓侭哝亍傯亢像他働伛僔倆傝乔僳亇佊伪䶬侇䶺佻亣伧刱佑协佻势偅凳兄冐"
u"仑儗亸冒付凃伦劍侺勯伛匊侶嚂僇夾凍媘動宱些冞于吽乔啬並咩东吖亠偹乢偃乙侗于佬亷佛伸倓佀倐佾侮偎仈冩丱佻僽倧償偮傹兦冑劐冧俖列偋卸倹劬傽冀兒儨侓冧俥卡俅半俎則俯冽䶝䘅乆䏓信䈩偤䈟僥䊩侅俥侣傩俗冱债冶傀兘俹傖偢偖働佗冫似励侞修傀倔偪倣侼偺伩僰伦侗侜俈侪俭依倖侠偆侨侸冟侪冸侧傥俴俸偌們侫侲倣䶨傿䱶关䴛刪丬侂侽侙丠俞䴣偊䵕僇䷻佚俏佱主侞䳻俀䴂俢䶿伔凗乐冪䷭值丈侄丯俧侟凕凧呩厯啌哤啿啗咡佑凛兇哜匘嘿哈噂啠喿佤乐俻䭟佷䫩俙䰀倃䴵偰俥剣偊呬僮嗢兌嚊兹伹傠侵傄偾僓唺匨噄厬倛僧儉兡冧八劻册厊冾"
u"佼侶侥俦偁偠內傰剛僢侬俭倈俅傖係刱侧厈俀侸倛俳倣偁债儧倿凴倲俬倛側储儘兆刼刊匊刻佔他佣仇侄伥冗倱厛僕倡冭傰卷儦哇刀喒劏嗱供傋侾傺俶僞傩儵儾冊佰偬俁傐倏傮億僽凢傍侕俢俚侙倢佚僚住兮伾侄佤使佉住令倃侀僴傂佮佻佌侻侾儉偫剐儁包佬侌佽価俧侺僲俥刌倧佼佌侓伄俹乱儋䵧刎䴄修似喖䯯塓䪷奝䬵媸䮨侕偨俄僄俦僾傆倮僤侀侘侲偍会傋伕僮保决兒侳伎傇䷬僞亡儷侭写傮但仟伝乸休之佭亮僤伳來亡佢丌作䶠傀䴨兰䶢併䵿偎䬀儕䦦凯䧒勊䬁例伒偂亦偠乾傕伧僁以伂儥伯吢佖嗦佡嗎伦喂侒倚依儤侍入俌冒俻凵佖伟偌丘僙䵵兣䴹剼䴮"
u"伥乲侖䮪佽䩲倁䮻傇䲄佔伕佫䵜佳䴈何䷍佅付兏䘤冼䑓册䒕冑䒓凚䒮咱䞨啁䚩呲䝵咒䟅咰䟷唕䦣嘵䢪喲䥓嗼䦶嘨䨒哪䠅国䕊塷䎜妔䏣妸䑔啦䠧址䘡堍䖚塵䖍墠䗠嘑䫓嚰䩍囟䪺囎䪴噙䪳困䨑塀䥈在䧸坻䩤埪䩬啕䦮坯䡎埗䡬埴䡳埽䡞场䩊奚䡫妋䝡妷䝕娄䝵侃侃倩侁僐倹劲偧匾僊夾䷊姘䶕娌䵼娮䵄娕䵢垍丆姙䶋娒䵼娘䵓娯䶑侍倁俦偔倆偻倷傘倈備伙俯他偤亶偟仙偅依倧侈僀侩净俜冨偨儙剛債俔俹偘傄僱僋凕僠半傯佃倎伜傞优僇仺僘伒僮例儑侬厝俔咷便吃俌厓佧傟侀円侼凘倅冶偟冭侊儻倁千偑吲僄呅冔吜侘例俎享信丗倍丈偺万佗倌佂份伆䶮亨䴧䷹䵔"
u"伯兖佢友伌吷亙匣乌劗佅偯伔偸伄偀仏倣亽倫佦佹你侀佻俆倛俱傫保俌倅其僤劤兙匳冥哬刧侔俶侬借俣侳偦伓傲亓価儬個卒倈协偒匞傾区佑兏侘厪俚咜偞喦儉嗘丝僧䵸剼䵹剈䵻凅䶄几伵儫佉吃仠唡亦唎亭唗佉債伖克伲内佐冸偰厞佪凖何叙体吝侮卪倘匣偁倢剞冤厥到吖剭嗈儯佘偄佄冀佫初俴劘倕匮华偵匮儕南兪勴兺効兢卝偒升偒勢傃劇傅劖僲叢储吒傯呕僅吾傯呤偪呏僩吴儉呏僽吹僓吏傰坵劙坎勤坘卖圜叜団吙埚傒埒僂埖兔城凂垙凗佺卢倫匐偰勓僾勉匡勍丽卆乹去从句伈叿併呩䷔匹䶏卵䶒半䶾匯亼发䷧厐久営仓嚍伭嚧俲囬䮉勸䬤啃䫦嘯䬗嗣䭰嗂"
u"䯥卓䰄嘟䰧圧䱞埒䶋堮䳿呿䶌噁䷾圆乵垘仵堻丏卙䷧咎䷛咧䷗咚久咀丧危伓嘻侄埇俫堒偣塗亷劵亭劈云劉今刾俓劽事南乵咆享唒以啌低啻䨬噄䩜坋䪽埘䫶垥䬉垅䵘埮乔妟伈媵侘媨俧媾侔堻倸夐傳妆僖妬儱姌䷓埫䶪堷䶁堞䶘堌䶺基僼凩傝刨傮刡傚刑冂冰冴儠勃佺卻俊叜倚咜伶僝凭像凼儾凜冃凷剧凣儁剽儩叜冂咋凂呻劬厕傸劣傚吱偺咘偽哋勶啋呖剗吣冹各僊名傀变俼匌吀勡吰匳呠厁呍叡叩勓吖功唔勁嗖勴嘻卲嚁僝唛冄嚈凜囈刼噫叆嗥僴唥僾唝僋唻僌唥儒咧呚啍哄嗆啑囝啱坓啷坍呄叨向厹味厦咥吗咼吂嚸周嚦喕四嘈圈噠圇嘲哞噥啹埶嘬壔噪墡园埝"
u"啻喃哖唄呿咾咯吲唄厂區圳叉堁吹塿呰塯唐堵兑堑凈奥刻娉劦姲匠姓凌嚄冢噥刉嚵刕噺刎噬䢾嗁䜯塌䝻孍䟳嬶䟖媤䫐垨䧪婘䩸屫䫬屰䭰屈䴿墈䳳孔䴌岩䴲峐䴮岴䵽壪䶨宜伵嶪倬帍儃幩䴉塾䳇孫䷝嶴亮工伿巕俄奘倨宑傝屚僯屬僪屳侦塕偏寉凤帚匌庀呂幾侰塳倊寄傋崌債崢僇崪儲墧刦孢匘屢卑屳卟岂兵塺冸妢儢埑兯圙凣嚉凳墢匐孬厫岎叔峃后峝僼壓净宋刿屇剕屧刾岬劗塨厱嬥呦尺咳屫哧屃叀埏問婱嚏寡囍寎圦宂叵堬唿婺單安嘑宝噧宄卧坞吁墙匄圣匲噄厒啼匬埉咎媘唗嬑唫嬍唢嬺唤囆囎壽圖夿圸夦圮夠啝囔圮妍堡孻增孳夯孙嗋囦囈墟噂夬嚷夔囥夌"
u"唂坚噙奻噞媓囚寘垊嫡喎喒囙嚲嚐嘱囈嘌国嘮唷坑噾墻嚣壭囜夾囕奩唡噹嚐塈嘴堆噌埐噿垥唆厕唯厲噥呁囍咺囦員嗤咫圵喃坐啫垉啤垦唵圛唪墶嚬墼圖壜坞壔坬嚋嗁塒堎墊夶壒夾夡奥嘼啢堁囒堖團墉圦墋圇坙唀壓嚤夌坷奭垻妹埻囄呱堭喜培嗁堒喵塍喊啽儶喵兣嘌凗嘪凾噺刯墅俤婞俻娶俇姷侬奿侣塳劑娅匚娍半姱占娛卽墻兀媟冟媶凜嫲刁嬢刌堠克奇冥奚凷夼制夺刣僣凎劊叞劕励劕偹剞侴倃伛偝以傅亠傟亗傧亟偋办儿嗟儜啗偷刕倖傜傍別凑啓划啢冧務兘優偛匋兆嘍僼印傩倷偣俵傝匚凒噂儿厸僫僜僀儍侬俚俐倌俓倁俙倅俩债傓勼冦嘏儐厴偼僥借傼"
u"偝匟儯問傦凜偬佾傀僦侇侂侊侃例侅侌侇侍侊侠佯侾佗俛佡俱侖俢侚侮傻俜兄倅内候冒傇僋俖俅倀倍倮偭傢僼儽兴储劄凞呶凅凟冕侂其俽傼勢兝匹僻侩僉䴲働侻偎勉僈呞傕劏債儧傹冎倻剤偷匩們傟俴亦倇偹偻勉儖咍儐冘兜优养倧兮偤勀六勸凇厊冦另倢刦佩卼丰同䱀叛䴌匲䶓剣傂呛俟啓乢喃仛啈倁冪兯勢刋卌倓卷䷼匱伅儾兎划値剨䵅劮䮸劅䶼優佩刑䲟勛䩤匝䬰卂䶺兡剆劍匼労倕化䴳勶也克割剷咁劶几動予勨乕傞侺優䷇冣䲅凭䱵凱䳌傶凵净咒冹启冝剈其兟債凹冉势冋倚冯䷼凋低儊侔剁䲮匘䬋勳䱮勍伄偝凵儉伻冺䰽冚䱐兽侔僻冡凋倇効䴦医䰶匰亃"
u"傄劼兌匡內俟免䶑兎仙六了勩䯑厩䮷叓乲又傭倰僥傳儕兆兿冀冷冠凝俵傱偤僝傒偫傪倍傫偯僥僉冢冹判剀剎劄剉劄儮倀击䴆劲䩩办䭐劁丷倿冾偆佣偞䲁借䱟倢佐僚儤冈亊冶䯠冋䯼凂乬傩刮傻倛傩䴕傶䱦僛侁僌劵僧凕傩亾傣䳮傪侷俟剴倛冡偍事偈䵪偗便偫剀傭冇傥伴傚亾像儙修于傧䫵僨䥦偢䱱倗佌倅倈做䲣側䩹倠䲥俽侖俨件値䭓倗䤍俎䯟俎伇健仹免䭶冝䦪免䰁儺亠倿丳兜䪤凧䣘兝䯗儮乜傯俐况䱗功䥬剦䭄剅乛傪伐兺䮖刵䥾刏䯌刍亓倻傹偽䷮储䯹偞䶲偦傇台刞哹佹喍伴嘋倐嘬侩啟剽噾剉场凕埃凇堕儗卑厘呦嘥唘奕啂奈咲嚬叹卋問嚁嗝姱喳夒哳嗸"
u"佑伖劖䳜坣䤍墏䞏夕䘝僻刖凡厶凧匕則剺剭剷刯兮发吅呦哗哽啍喏喻傧傣兮儑凓儁劵傻厎僠偄億偎傪俋侁俖伃倢侽傉偐嘐各壦噆姛埖媆壈凫凍历吆吺哝哦唹啳喤債共儳勔刡卆劢北剚劵儝僭卸侙嗚乿団价圿佁堊䨍妡䢊娓䞓婁䝿媃䝬偔低僽乵兣䷵凓䷒勎䷙倫估儬䷚凋䳇刯䲄劂䲅偔信凩乑卮䲽哑䯒啗䭔刻䷢厱䪭唒䠨啞䡺嘃䤕刂亾厣䶥咹䱈喴䯙嘲䮏偂修兊偀凸侰劾伯厘伸僈凫凅匝刿剽剬冧剷儴僘兗冷剫剄勲动剷勩剤僧剃冐區刼口勂吾匁咍俤俗偊俔偾俨傎俬傐俯僢丂冏䳳列䰮劁䱉劤䱥僞傗凷傣加傹博儛叮儍冂侇単䴘咪䮯唄䶺唹傇兆儅匊俱呿乛啡乔啽偗"
u"刎偉卌僎叙劾咁卩咚县兆共則剹勭勿压匵厸単円侧匷佗吉丣咆䵧咮丈凅儷厶厭咨厸哴兤唞伸侮亳刻䴀央䠲婪䙖宬䍹佶伱叏䰙处䡍娱䜭孭䕻倖佭偝伐哆䰃奆䤌媫䜸俾偾個倞卅䷃壤䤜娎䟫匎傡嗝刹埵区奛勈娾凜剾凁唾卭嚸啗坁嗬埿嘖剌冎咄千嘮劂坼僼塞僅剶儨唎儡囉优堁亹壗儁刓偒吊举唩䳢嘒亢嚉冈凣允吒儣啺俹噓倗囹剝割伥咑亓嘐䳰圸䮿域䱧厢剻壦噔婼墩宐家它嬨佛住增喝奦喦婬基宙娓侉侱壤嗾姪圩完娾岞屖侮佩办兝夵嘆婂垜孎婉佮佭兪僯壊嘵姌型嫫娎佯仐佗伬厬劗塃嘴姕堲俇侊侳侰吖剆夶唒娾囁匒仳嘰亖塤仾姵乐嫰䳯劍償嘺博墟哈姲喝媛嘖"
u"努俌哜傍嘱侶坩丨堢䴢勃住哶伛坻偆奔傣娡倝即代嚒䳱壿䫴嫠䫾屎䳍堵䱫媝䭮孂䫆宆䮨寢䰵刪依咱佡嘱佶嚾偝囒倭勘佼喹佗壼倀孍僞居傟冘偳囀䴔娮䩜宐䬛岽䫸助偰噌俫墴倘奠僆夀儚劷僷唗剜堁佷実䮕嵅䲇埘䫩姵䪉嬔䰠审䯸屯䭲包丮喳䰝埇䫘夅䱄姲䷂刹佅哄估囚䶗垖䱐垡䲞匤乼噴䷂外亄媢俣寕佻刊儝哲傂圌佳塼侼奜倦剮兺咀叡嘻勠圲典堐冫匋僶噝凝墮凙姟劓嫜吱勉冇嗷千墋員妹嗻婲噠匥傼嚇劙姛厙屌唗嵖噳劣僾啮刮墦僡嬕侴尲倎佑俽俇佽倕仲傡伩冑伧噴厹夁响嫾圅岄壑岰堭坨咤妇噿婄墍嫥婇婜奟嚲哨夘囤婼妒宎寏嫾娨囂咼奖囦孈姟屴岩宺嫔"
u"呬咴嘉嚉坥奺執姤垏垢噞勪墈匌妁匕姗占姫匠址去妩呎嫥化富启尽咖匢勱唹咺噟囉圙圯坹噳";
	static constexpr int motionRoots[]={0,989,2188,3119,3990,};
	// A short history, expressed in a coordinate frame pointing toward the
	// observer. The side axis is reflected with lateral speed. Distances and
	// terrain samples are local; the regression uses no map or seat identity.
	bool forecastDuel(const Obs &o,int k,int f,int delay){
		if(n!=2 || !o.p[k].vis || f<10)return false;
		Actor &e=actor[k];auto &p=o.p[k];auto &observer=history[f%HISTORY];
		const auto &dart=o.d[k], &incoming=histD[f%HISTORY];
		V here=pos(p),to=pos(observer)-here,axis=to.unit(),side=axis.side();
		if(to.len()>11000 || to.len()<300)return false;
		double sign=vel(p).dot(side);if(std::abs(sign)<30)sign=(home-here).dot(side);
		if(sign<0)side=side*(-1);
		double x[35]{};int count=0;
		auto add=[&](double a){x[count++]=a;};
		auto vector=[&](V v){add(v.dot(axis));add(v.dot(side));};
		add(to.len());add(p.st);add(p.timer);add(p.cd);add(dart.st);add(incoming.st);
		add(observer.st);add(observer.timer);add(p.expose);vector(vel(p));vector(vel(observer));
		for(int a:{3,7}){
			const auto &past=trail[k][(f-a)%TRAIL];
			vector(past.frame==f-a?(here-past.p)*(1./a):vel(p));
		}
		vector(dart.st!=D_HAND?pos(dart)-here:V{});
		vector(incoming.st!=D_HAND?pos(incoming)-here:V{});
		vector(home-here);vector({double(p.ax),double(p.ay)});add(dart.left);add(std::min<i64>(16,dart.age));
		for(V a:{axis,axis*(-1),side,side*(-1),(axis+side)*.707,(axis-side)*.707,(side-axis)*.707,(axis+side)*(-.707)}){
			int mask=0,bit=1;
			for(int length:{650,1400,2550}){int tile=cell(here+a*length,5-delay);if(tile!=C_PIT && tile!=C_WALL)mask|=bit;bit*=2;}
			add(mask);
		}
		const short *paths[5];V mean[6]{};
		for(int m=0;m<5;m++){
			int j=motionRoots[m];
			while(motionNodes[j].feature>=0){
				auto &node=motionNodes[j];
				j=x[node.feature]<=node.threshold?node.left:node.right;
			}
			paths[m]=motionLeaf[motionNodes[j].left];
			for(int a=1;a<=5;a++)mean[a]=mean[a]+(axis*paths[m][2*a-2]+side*paths[m][2*a-1])*.20;
		}
		int lo=0,hi=0;
		for(int m=1;m<5;m++){if(paths[m][5]<paths[lo][5])lo=m;if(paths[m][5]>paths[hi][5])hi=m;}
		for(int model=13;model<16;model++){
			V delta[6]{};
			for(int a=1;a<=5;a++){int m=model==14?lo:hi;delta[a]=model==13?mean[a]:axis*paths[m][2*a-2]+side*paths[m][2*a-1];}
			for(int h=0;h<=H;h++){
				double phase=std::min(5.,(h+delay)*.25);
				int lower=int(phase);double part=phase-lower;
				V q=here+delta[lower]*(1.-part)+delta[std::min(5,lower+1)]*part;
				if(h<e.freeAfter && p.st!=S_DASH && p.st!=S_RECALL)q=e.path[0][h];
				if(cell(q,h)==C_WALL || (cell(q,h)==C_PIT && p.st!=S_DASH && p.st!=S_STUN))q=e.path[0][h];
				e.path[model][h]=q;e.modelHand[model][h]=e.modelHand[0][h];
			}
		}
		return true;
	}
	void matchMotion(const Obs &o,int k,int f,int delay){
		Actor &e=actor[k]; trajectoryWeight[k]=0;
		for(int m=10;m<NMODEL;m++)std::copy(e.path[0],e.path[0]+H+1,e.path[m]);
		if(o.p[k].st!=S_FREE || !o.p[k].vis || f<30 || n>4)return;
		struct Sample {double score;int at;};
		std::vector<Sample> samples;
		auto frame=[&](int j)->const Footstep&{return trail[k][j%TRAIL];};
		const auto &cur=frame(f);
		for(int j=std::max(10,f-TRAIL+12);j<=f-H-delay;j++){
			const auto &old=frame(j);
			if(old.frame!=j || old.state!=cur.state || old.dart!=cur.dart)continue;
			if(frame(j+H+delay).frame!=j+H+delay)continue;
			double diff=0;
			for(int lag:{0,2,5,8}){
				const auto &a=frame(f-lag),&b=frame(j-lag);
				if(a.frame!=f-lag || b.frame!=j-lag){diff+=4000;continue;}
				diff+=(a.v-b.v).len()*(lag==0?1.5:.72);
				diff+=((cur.p-a.p)-(old.p-b.p)).len()*.19;
			}
			diff+=(cur.p-old.p).len()*.23;
			diff+=((cur.p-cur.observer)-(old.p-old.observer)).len()*.13;
			diff+=(f-j)*.70;
			if(diff<1650)samples.push_back({diff,j});
		}
		std::sort(samples.begin(),samples.end(),[](Sample a,Sample b){return a.score<b.score;});
		int used[3]{},count=0;double quality=0;
		for(auto sample:samples){
			bool ok=true;for(int z=0;z<count;z++)if(std::abs(sample.at-used[z])<4)ok=false;
			if(!ok)continue;
			const auto &start=frame(sample.at);
			for(int h=0;h<=H;h++){
				auto &next=frame(sample.at+h+delay);
				V pred=cur.p+next.p-start.p;
				if(next.frame!=sample.at+h+delay || (cell(pred,h)==C_PIT && next.state!=S_DASH && next.state!=S_STUN)){ok=false;break;}
				e.path[10+count][h]=pred;
			}
			if(!ok)continue;
			used[count++]=sample.at;
			quality+=std::exp(-sample.score/620.);
			if(count==3)break;
		}
		if(count){
			for(int m=count;m<3;m++)std::copy(e.path[10],e.path[10]+H+1,e.path[10+m]);
			trajectoryWeight[k]=0.86*quality/count;
		}
	}
	// Opponents receive delayed frames too. Preserve our actual movement while
	// rolling the observed frame forward. Never infer a real death from a rollout.
	double attention[MAXP][MAXP]{};
	int preferredEnemy[MAXP]{};
	void inferTargets(const Obs &o,int delay){
		V location[MAXP];
		for(int j=0;j<n;j++)location[j]=j==s?pos(history[(t-delay)%HISTORY]):actor[j].oldpos;
		for(int k=0;k<n;k++)if(k!=s && actor[k].valid){
			const Player &p=memory[k];
			double total=0,best=-1;preferredEnemy[k]=s;
			for(int j=0;j<n;j++){
				attention[k][j]=0;
				if(j==k || (j!=s && !actor[j].valid) || info().team[k]==info().team[j])continue;
				V d=location[j]-location[k];double length=d.len();
				const Player &other=j==s?history[(t-delay)%HISTORY]:memory[j];
				const Dart &weapon=j==s?histD[(t-delay)%HISTORY]:o.d[j];
				bool hidden=length>cf.see_r && !other.expose && cell(location[j],-delay)==C_GRASS &&
						 !dart_flying(weapon.st) && weapon.st!=D_RISE;
				double value=std::exp(-length/2250.);
				if(hidden)value*=.12;
				if(!los(location[k],location[j]))value*=.44;
				bool attacking=p.st==S_THROW || p.st==S_SLASH || p.st==S_KICK || p.st==S_DASH;
				if(attacking)value*=std::exp(1.5*V{p.ax*.001,p.ay*.001}.dot(d.unit()));
				if(weapon.st!=D_HAND)value*=1.28;
				attention[k][j]=value;total+=value;
				if(value>best){best=value;preferredEnemy[k]=j;}
			}
			if(total>0)for(int j=0;j<n;j++)attention[k][j]/=total;
		}
	}
	std::vector<double> armedMass[MAXP];
	void predict(const Obs &o){
		if(n==2)armedMass[1-s].assign(H+cf.delay+1,0.);
		for(auto &v:flights)v.clear();
		aliveEnemies=0; target=-1; double near=1e10;
		int delay=std::min<int>(t,cf.delay);
		Game base(info(),o);
		base.t=t-delay;
		base.p[s]=history[(t-delay)%HISTORY]; base.p[s].team=info().team[s];
		base.d[s]=histD[(t-delay)%HISTORY];
		for(int k=0;k<n;k++)if(k!=s){
			auto &e=actor[k]; const auto &p=o.p[k];
			e.valid=p.alive;e.enemy=info().team[k]!=info().team[s];
			if(!p.alive)continue;
			if(e.enemy)aliveEnemies++;
			if(p.vis){
				int stamp=t-delay;
				trail[k][stamp%TRAIL]={pos(p),vel(p),pos(history[stamp%HISTORY]),stamp,int(p.st),int(o.d[k].st)};
				grass[k].at=-1;grass[k].cells.clear();
				V v=vel(p);
				if(t-delay>lastSeen[k]){
					if(p.st==S_DASH && memory[k].st!=S_DASH)enemyDashes[k]++;
					if(p.st==S_FREE && (pos(p)-pos(memory[k])).len()<30)stillTime[k]++;else stillTime[k]=0;
				}
				if(lastSeen[k]!=t-delay-1 || p.st!=S_FREE)v={};
				if(lastSeen[k]==t-delay-1 && p.st==S_FREE)
					avgMove[k]=avgMove[k]*.66 + v*.34;
				else avgMove[k]=v;
				if(t-delay>lastSeen[k] && p.st==S_THROW && memory[k].st!=S_THROW){
					enemyShotCount[k]++;
					double range=(pos(p)-pos(history[std::max(0,t-delay)%HISTORY])).len();
					farShot[k]=std::max(farShot[k],range);
					const Player &seen=history[std::max<int>(0,t-2*delay-1)%HISTORY];
					V origin=pos(p),dir=V{double(p.ax),double(p.ay)}.unit();
					for(int b=0;b<5;b++){
						V pred=pos(seen)+vel(seen)*(3.25*b);
						double err=std::abs((pred-origin).dot(dir.side()));
						leadFit[k][b]=.7*leadFit[k][b]+.3/(1+err*err/(400.*400.));
					}
				}
				memory[k]=p;lastSeen[k]=t-delay;
				auto &f=pastForecast[k][(t-delay)%HISTORY];
				if(f.at==t-delay && f.category>=0){
					for(int m=0;m<NMODEL;m++){
						double error=(f.value[m]-pos(p)).len();
						double quality=1./(1.+error*error/(600.*600.));
						double &ema=skill[k][f.category][m];
						ema=.94*ema+.06*quality;
					}
				}
			}
			e.hidden=!p.vis;
			if(e.hidden){
				trackGrass(k,t-delay,pos(history[(t-delay)%HISTORY]));
				base.p[k]=memory[k]; auto &b=base.p[k];
				b.team=info().team[k];b.alive=1;b.unknown=0;b.st=S_FREE;b.timer=0;b.vx=b.vy=0; b.x=std::lround(grass[k].point[0].x);b.y=std::lround(grass[k].point[0].y);
			}
			e.oldpos=pos(base.p[k]);e.oldvel=vel(base.p[k]);e.state=base.p[k].st;
			int lock=(e.state==S_FREE || e.state==S_RECALL)?0:base.p[k].timer;
			if(e.state==S_SLASH)lock+=cf.slash_post;
			if(e.state==S_KICK)lock+=cf.kick_post;
			if(e.state==S_THROW)lock+=cf.throw_post;
			e.freeAfter=lock-delay;
			e.armed=o.d[k].st==D_HAND && e.state!=S_THROW;
			if(e.oldvel.len()<20 && e.state==S_FREE){
				e.weight[0]=.40;e.weight[1]=.12;e.weight[2]=.24;e.weight[3]=e.weight[4]=.12;
			}else{
				e.weight[0]=.40;e.weight[1]=.14;e.weight[2]=.24;e.weight[3]=e.weight[4]=.11;
			}
		}
		inferTargets(o,delay);
		int models=n>4?3:10;
		for(int model=0;model<models;model++){
			Game g=base;
			double possibleShot[MAXP]{};
			for(int k=0;k<n;k++)if(k!=s && actor[k].valid && actor[k].hidden){
				V guess=grass[k].point[(model==2||model==6)?1:((model==4||model==5)?2:0)];
				g.p[k].x=std::lround(guess.x);g.p[k].y=std::lround(guess.y);
			}
			for(int h=-delay;h<=H;h++){
				if(n==2 && g.p[1-s].alive && g.d[1-s].st==D_HAND && g.p[1-s].st==S_FREE)
					armedMass[1-s][h+delay]+=.1;
				if(h>=0)for(int k=0;k<n;k++)if(k!=s && actor[k].valid)actor[k].path[model][h]=pos(g.p[k]);
				if(h>=0)for(int k=0;k<n;k++)if(k!=s && actor[k].valid){
					actor[k].modelHand[model][h]=(g.d[k].st==D_HAND && g.p[k].st!=S_THROW);
					if(g.d[k].st==D_GROUND && (pos(g.d[k])-pos(g.p[k])).len()<cf.pick_r+250)actor[k].modelHand[model][h]=true;
					if(model==0)actor[k].weapon[h]=actor[k].modelHand[model][h];
				}
				if(h==H)break;
				Action actions[MAXP]{};
				if(h<0){
					actions[s]=histA[(t+h)%HISTORY];g.p[s]=history[(t+h)%HISTORY];
					g.p[s].team=info().team[s];g.d[s]=histD[(t+h)%HISTORY];
				}
				else{
					if(h==0){g.p[s]=o.me();g.p[s].team=info().team[s];g.d[s]=o.my_dart();}
					g.p[s].unknown=1;
				}
				V selfPosition=h<0?pos(history[(t+h)%HISTORY]):me;
				for(int k=0;k<n;k++)if(k!=s && actor[k].valid){
					V source=selfPosition;
					if(n==4 && preferredEnemy[k]!=s && (model==2 || model==3 || model==6))
						source=pos(g.p[preferredEnemy[k]]);
					const auto &e=actor[k];V p=pos(g.p[k]), chase=(source-p).unit();
					V dir=e.oldvel.unit()*clip(e.oldvel.len()/cf.run_v,0.,1.);
					if(model==1)dir={};
					if(model==2 || (e.state!=S_FREE && dir.len()==0))dir=chase;
					if(model==3||model==4)dir=h>=3?chase.side()*(model==3?1:-1):(dir+chase*.45).unit();
					if(model==5)dir=avgMove[k]*(1./cf.run_v);
					if(model==6){
						if(g.d[k].st==D_GROUND)dir=(pos(g.d[k])-p).unit();
						else if((source-p).len()>5000)dir=(home-p).unit();
						else if(g.d[k].st!=D_HAND)dir=chase*(-1.);
						else dir=(chase+e.oldvel.unit()).unit();
					}
					if(model>=7){
						V desired=(home-p).unit();
						V toward=pos(g.d[k])-p;
						double range=(source-p).len();
						if(g.d[k].st==D_GROUND || g.d[k].st==D_BACK || g.d[k].st==D_CALL)
							desired=toward.unit();
						else if(range<6100){
							if(model==7)desired=e.oldvel.unit();
							if(model==8)desired=(chase.side()*(e.oldvel.dot(chase.side())>=0?1:-1)-chase*.45).unit();
							if(model==9)desired=(chase+e.oldvel.unit()*.55).unit();
						}
						dir=desired;
					}
					if(e.hidden && (h<1 || cell(p+dir*cf.run_v,h)!=C_GRASS))dir={};
					V next=p+dir*cf.run_v;
					if(cell(next,h)==C_PIT){
						V a=dir.side(),b=a*(-1);
						if(chase.dot(a)<0)std::swap(a,b);
						if(cell(p+a*cf.run_v,h)!=C_PIT)dir=a;
						else if(cell(p+b*cf.run_v,h)!=C_PIT)dir=b;
						else dir={};
					}
					actions[k]=command(dir);
					if(g.p[k].st==S_RECALL)actions[k]={};
					if(model==6 && g.d[k].st==D_HAND && g.p[k].st==S_FREE && !g.p[k].cd && (source-p).len()>2300 && (source-p).len()<4150 && h<1)
						actions[k]=command({},A_DASH,chase);
					if(model==6 && g.d[k].st==D_HAND && g.p[k].st==S_DASH && (source-p).len()<2100)
						actions[k]=command({},A_MELEE,chase);
					if(model>=7 && !e.hidden){
						auto &victim=g.p[k];
						int ix=std::max<int>(0,std::min(t,t+h-delay))%HISTORY;
						V seen=pos(history[ix]),seenVel=vel(history[ix]);
						V aim=(seen+seenVel*(model==7?1.:5.)-p).unit();
						double range=(seen-p).len();
						if(g.dash_moving(victim) && range<2150)actions[k]=command({},A_MELEE,aim);
						if(victim.st==S_FREE){
							bool held=g.d[k].st==D_HAND;
							if(range<1550 && model!=8)actions[k]=command({},A_MELEE,aim);
							else if(model!=8 && held && range<(model==7?3900:4800))
								actions[k]=command(dir,A_THROW,aim);
							else if(model==9 && !victim.cd && ((!held && range<4200) ||
								(g.d[k].st==D_GROUND && (pos(g.d[k])-p).len()>1900 && (pos(g.d[k])-p).len()<3900)))
								actions[k]=command({},A_DASH,dir);
							else if(model==7 && g.d[k].st==D_GROUND && (pos(g.d[k])-p).len()>2600 && range>4600)
								actions[k]=command({},A_RECALL);
						}
					}
				}
				if(n==2 && (model==7 || model==9)){
					int k=1-s;
					if(o.p[k].vis && actor[k].valid){
						int ix=std::max(0,std::min(t,t+h-delay))%HISTORY;
						auto &seen=history[ix];auto &d=histD[ix];
						bool hide=cell(pos(seen),h-delay)==C_GRASS && !seen.expose && (pos(seen)-pos(g.p[k])).len()>cf.see_r && d.st==D_HAND;
						if(!hide){
							Action a=simulatedReply(g,k,h,seen,d,model==7?0:4);
							if(h<=1 && a.act==A_THROW && (g.p[k].st==S_FREE || g.p[k].st==S_RECALL)){
								auto p=estimateReply(g.p[k],g.d[k],seen,d,h);
								possibleShot[k]=clip(.18+p.p[A_THROW]*1.05,.18,.92);
							}
							actions[k]=a;
						}
					}
				}
				Dart before[MAXP];std::copy(g.d,g.d+n,before);
				g.over=false;g.step(actions);
				if(h<0)restoreContact(g,t+h+1);
				if(model<5 && h>=0)for(int k=0;k<n;k++)if(k!=s && (actor[k].valid||dart_flying(before[k].st))){
					if((model==0 || before[k].st==D_BACK || before[k].st==D_CALL) && (dart_flying(before[k].st)||(before[k].st==D_RISE && g.d[k].st==D_CALL))){
						flights[h+1].push_back({pos(before[k]),pos(g.d[k]),k,model});
					}
				}
				if(n==2 && h>=0 && (model==7 || model==9)){
					int k=1-s;
					if(possibleShot[k]>0 && before[k].st==D_OUT)
						flights[h+1].push_back({pos(before[k]),pos(g.d[k]),k,model,possibleShot[k]*1.15});
				}
				for(int k=0;k<n;k++)if(k!=s && actor[k].valid && !g.p[k].alive){
					auto &p=g.p[k];
					if(p.cause==K_FALL){p.x=p.px;p.y=p.py;p.vx=p.vy=0;}
					p.alive=1;p.st=S_FREE;p.timer=0;g.d[k]=before[k];
				}
			}
		}
		for(int k=0;k<n;k++)if(k!=s && actor[k].valid){
			auto &e=actor[k];
			e.armed=e.weapon[0]||e.weapon[3];
			if(models<10)for(int m=models;m<10;m++)std::copy(e.path[0],e.path[0]+H+1,e.path[m]);
			matchMotion(o,k,t-delay,delay);
			bool learned=forecastDuel(o,k,t-delay,delay);
			int cat=e.state!=S_FREE?3:(!e.armed?2:(e.oldvel.len()<50?1:0));
			auto &f=pastForecast[k][(t+4)%HISTORY];
			f.category=e.hidden?-1:cat; f.at=t+4;
			double sum=0;
			for(int m=0;m<NMODEL;m++){
				f.value[m]=e.path[m][4];
				double mix=trajectoryWeight[k];
				double prior=m>=10?mix*.46:(m>=7?0.12:m==5?.24:m==6?.12:e.weight[m])*(1.-mix);
				if(o.d[k].st==D_GROUND && m==6 && e.oldvel.len()>65 &&
				   (pos(o.d[k])-e.oldpos).unit().dot(e.oldvel.unit())>.80)prior*=3.4;
				if(stillTime[k]>=5 && !e.armed && (m==0||m==1||m==5))prior*=2.4;
				if(m>=13)prior=learned?1.5*(m==13?.6:.2):0.;
				e.weight[m]=prior*std::exp(3.2*skill[k][cat][m]);sum+=e.weight[m];
			}
			for(double &w:e.weight)w/=sum;
			for(int h=0;h<=H;h++){
				double armed=0;
				for(int m=0;m<NMODEL;m++)if(e.modelHand[m<models?m:0][h])armed+=e.weight[m];
				e.weapon[h]=armed>.31;
			}
			e.armed=e.weapon[0]||e.weapon[3];
			if(n==2 && contactFrame>t-delay && contact==EnemyParry){
				e.freeAfter=std::max(e.freeAfter,int(cf.slash_post)-(t-contactFrame));
				e.state=S_SLASHED;
			}
			if(e.enemy){
				double d=(e.path[0][0]-me).len()+(e.hidden?800:0);
				if(d<near){near=d;target=k;}
			}
		}
		crowdActivity=0;
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy)
			crowdActivity+=std::min(2,enemyShotCount[k]);
		crowdActivity=aliveEnemies>=2?clip(.20+crowdActivity/std::max(1,aliveEnemies)-.0015*t,0,1.):0.;
		for(int k=0;k<n;k++){
			rival[k]=-1;nearestOther[k]=30000;
			if(!actor[k].valid)continue;
			for(int j=0;j<n;j++)if(j!=k && j!=s && actor[j].valid && info().team[k]!=info().team[j]){
				double d=(actor[k].path[0][0]-actor[j].path[0][0]).len();
				if(actor[j].hidden && d>cf.see_r)d+=2300;
				if(d<nearestOther[k]){nearestOther[k]=d;rival[k]=j;}
			}
		}
	}
	// A visible dash can already be several movement steps ahead of the observation.
	// Enumerate the endpoints at which it can turn into a slash or kick.
	void knownDash(const Player &p,int k,bool observedUnarmed){
		if(p.st!=S_DASH)return;
		Body b{p.x,p.y,p.vx,p.vy}; V axis{p.ax*.001,p.ay*.001};
		for(int f=0;f<p.timer;f++){
			int timer=p.timer-f;
			bool moving=timer>cf.dash_post && timer<=cf.dash_t+cf.dash_post;
			if(moving){
				Body stop=b;
				bool ok=true;
				int start=f-std::min<i64>(t,cf.delay);
				bool kick=start<0?observedUnarmed:!actor[k].weapon[std::min(H,start)];
				int windup=kick?cf.kick_pre:cf.slash_pre;
				int h=start+windup;
				for(int i=0;i<windup;i++){
					move(stop,{});if(cell(pos(stop),start+i)==C_PIT)ok=false;
				}
				if(ok && h>0 && h<=9)lunges[h].push_back({pos(stop),1.8,kick,k,true});
			}
			move(b,moving?axis*cf.dash_v:V{},moving);
			if(timer==cf.dash_post+1){b.vx=rdiv(b.vx*cf.run_v,cf.dash_v);b.vy=rdiv(b.vy*cf.run_v,cf.dash_v);}
		}
	}
	struct Shadow {V a,b;double w;};
	std::vector<Shadow> shadows[H+1];
	struct Lunge {V center;double weight; bool kick;int k;bool observed=false;};
	std::vector<Lunge> lunges[H+1];
	// A throw or dash begun since our last visible frame has no observed dart
	// yet. Estimate the attacker's aim from the frame they could actually see.
	void speculate(const Obs &o){
		for(auto &v:lunges)v.clear();
		for(auto &v:shadows)v.clear();
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
			auto &e=actor[k];
			knownDash(o.p[k],k,o.d[k].st!=D_HAND);
			double range=(e.path[0][0]-me).len();
			if(range>cf.range+1600)continue;
			if(e.hidden && t-lastSeen[k]>20){
				if(!e.armed)continue;
				for(V origin:grass[k].point){
					if((origin-me).len()>6600)continue;
					for(int r=-int(cf.delay);r<=0;r+=2){
						int ix=std::max<int>(0,t+r-cf.delay)%HISTORY;
						const auto &viewer=history[ix];
						auto ds=histD[ix].st;
						bool hidden=cell(pos(viewer),r-cf.delay)==C_GRASS && !viewer.expose && !dart_flying(ds) && ds!=D_RISE && (pos(viewer)-origin).len()>cf.see_r;
						if(hidden)continue;
						for(double lead:{2.,7.}){
							V ray=(pos(viewer)+vel(viewer)*lead-origin).unit(),a=origin;
							for(int age=0;age<8;age++){
								int h=r+cf.throw_pre+age+1;
								V b=a+ray*std::max<i64>(cf.dart_vmin,cf.dart_v-age*cf.dart_dec);
								if(!los(a,b))break;
								if(h>0 && h<=9)shadows[h].push_back({a,b,0.12});
								a=b;
							}
						}
					}
				}
				continue;
			}
			for(int r=-int(cf.delay);r<=(n==2?6:2);r+=2){
				if(r<e.freeAfter)continue;
				int ix=std::min(t,std::max(0,t+r-int(cf.delay)));
				const Player &seen=history[ix%HISTORY];
				bool concealed=cell(pos(seen),ix-t)==C_GRASS && !seen.expose && !dart_flying(histD[ix%HISTORY].st) && histD[ix%HISTORY].st!=D_RISE && (e.oldpos-pos(seen)).len()>cf.see_r;
				if(concealed)continue;
				V origin=r>=0?e.path[0][r]:e.oldpos+(e.path[0][0]-e.oldpos)*clip(1.+double(r)/std::max<i64>(1,cf.delay),0,1);
				if(range<6100 && o.p[k].cd<=r+cf.delay && r<=1){
					for(double lead:{1.,6.}){
						V expected=pos(seen)+vel(seen)*lead;
						V axis=(expected-origin).unit();
						for(int travel=1;travel<cf.dash_t;travel++){
							int start=r+cf.dash_pre+travel;
							bool kick=start<0?o.d[k].st!=D_HAND:!e.weapon[std::min(H,start)];
							int h=start+(kick?cf.kick_pre:cf.slash_pre);
							if(h<1||h>9)continue;
							V end=origin+axis*(cf.dash_v*travel+cf.dash_v-cf.acc+std::max<i64>(0,cf.dash_v-2*cf.acc));
							double strike=(end-expected).len();
							if(strike>cf.slash_reach+550 || cell(end,h)==C_PIT || !los(origin,end))continue;
							double w=(enemyDashes[k]+1.)/(enemyDashes[k]+enemyShotCount[k]+2.);
							if(kick)w=std::max(w,.52);
							lunges[h].push_back({end,w,kick,k});
						}
					}
				}
				double pickupReady=n==2?armedMass[k][r+cf.delay]:0.;
				bool suspected=n==2 && o.d[k].st!=D_HAND && pickupReady>.06;
				if(!suspected && (!e.armed || !e.weapon[std::max(0,r)]))continue;
				double likelihood=1.;
				if(n==2 && !e.hidden){
					Player projected=o.p[k];projected.x=std::lround(origin.x);projected.y=std::lround(origin.y);
					projected.st=S_FREE;projected.timer=0;
					Dart ready;ready.st=D_HAND;
					auto reply=estimateReply(projected,ready,seen,histD[ix%HISTORY],r);
					likelihood=clip(.23+8.*reply.p[A_THROW],.23,3.5);
				}
				for(int bucket=0;bucket<5;bucket++){
					double lead=3.25*bucket;
					V predicted=pos(seen)+vel(seen)*lead;
					if(seen.st==S_DASH){
						int ticks=std::max<i64>(0,std::min<i64>(cf.dash_t,seen.timer-cf.dash_post));
						predicted=pos(seen)+V{seen.ax*.001,seen.ay*.001}*(cf.dash_v*std::min<double>(ticks,lead));
					}
					V aim=(predicted-origin).unit(),a=origin;
					double left=cf.range;
					for(int age=0;age<15 && left>0;age++){
						int h=r+cf.throw_pre+age+1;if(h>9)break;
						double dl=std::min(left,std::max<double>(cf.dart_vmin,cf.dart_v-age*cf.dart_dec));
						V b=a+aim*dl; left-=dl;
						if(!los(a,b))break;
						if(h>0){
							double w=(.18+leadFit[k][bucket]*.21)*(h<=r+cf.delay+3?1.:.38);
							w*=likelihood;
							if(suspected)w*=2.2*(.42+.58*pickupReady);
							if(aliveEnemies>=2)w*=.25+.9*attention[k][s];
							shadows[h].push_back({a,b,w});
						}
						a=b;
					}
				}
			}
		}
	}
	// Reconsider the strategic destination less frequently than the tactical
	// controls. Grass exposure, escape space, and future waves change its value.
	// Exposure when approaching a fight from the side. An opponent whose
	// nearest rival is close can still turn on us if we cross its firing line.
	double flankScore(V p,int k) const{
		const auto &e=actor[k];V origin=e.path[0][0],delta=p-origin;
		double range=delta.len();
		if(range>8900 || range<2500 || rival[k]<0)return 0;
		V other=actor[rival[k]].path[0][0]-origin;
		if(nearestOther[k]>5900 || !los(origin,origin+other) || !los(p,origin))return 0;
		double separation=delta.unit().dot(other.unit());
		double angle=clip((.78-separation)/.64,0,1.);
		double engagement=clip((6400.-nearestOther[k])/2800.,0,1.);
		double distance=clip(1.-std::abs(range-4900)/3000.,0,1.);
		return angle*engagement*distance;
	}
	double exposureToCrowd(V p,int h,const Obs &o,bool opening=false) const{
		double first=0,second=0,crossfire=0;
		V axis[MAXP];double risk[MAXP]{};
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
			const auto &e=actor[k];V from=e.path[0][h],delta=p-from;
			double distance=delta.len();
			if(distance>9700)continue;
			bool concealed=cell(p,h)==C_GRASS && o.me().expose<=h && !opening &&
					  !dart_flying(o.my_dart().st) && o.my_dart().st!=D_RISE && distance>cf.see_r+300;
			axis[k]=delta.unit();
			double visibility=concealed?.10:los(p,from)?1.:.22;
			double alternate=nearestOther[k];
			double available=clip((alternate+1600-distance)/3200.,.10,1.);
			risk[k]=visibility*(e.weapon[h]?1.:.48)*available*clip((8700-distance)/4000.,0,1.4);
			if(risk[k]>first){second=first;first=risk[k];}else second=std::max(second,risk[k]);
			for(int u=0;u<k;u++)if(risk[u]>0)
				crossfire=std::max(crossfire,std::min(risk[k],risk[u])*(1.-axis[k].dot(axis[u]))*.5);
		}
		return first+1.3*second+crossfire;
	}
	bool seekPickup=false;
	V pickupPoint;
	int pickupGoal=-1;
	// A dart in a pit or jammed against a wall may still be picked up from
	// an adjacent cell. Compare the route to that cell with channeling.
	void pickPlan(const Obs &o,const std::vector<int> &dist){
		seekPickup=false;pickupGoal=-1;
		if(o.my_dart().st!=D_GROUND)return;
		V drop=pos(o.my_dart());double best=1e10;
		for(int j=0;j<(int)dist.size();j++)if(dist[j]>=0 && border[j]){
			V p{double(cell_center(j%live.nx)),double(cell_center(j/live.nx))};
			if((p-drop).len()>cf.pick_r+180 || circle_hits_wall(live,cf.body_r,p.x,p.y))continue;
			double time=dist[j]*(CELL*.1/cf.run_v);
			for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy && actor[k].weapon[std::min<int>(H,std::lround(time))]){
				V enemy=actor[k].path[0][std::min<int>(H,std::lround(time))];
				if(los(p,enemy))time+=clip((4500.-(p-enemy).len())/1300.,0.,2.5)*4.;
			}
			if(time<best){best=time;pickupGoal=j;pickupPoint=p;}
		}
		double channel=cf.recall_pre+4.+(drop-me).len()/cf.recall_v;
		seekPickup=pickupGoal>=0 && best<channel+4;
	}
	double channelSite(V p,int after) const{
		double risk=0;
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
			const auto &e=actor[k];V q=e.path[0][std::min(after,H)];
			double d=(p-q).len();bool clear=los(p,q);
			double danger=clear?clip((7300-d)/2500.,0.,1.9):0.;
			if(!e.weapon[std::min(after+8,H)])danger*=.40;
			risk=std::max(risk,danger+clip((3900-d)/1800.,0,1.5)*(clear?.8:.35));
		}
		return risk;
	}
	double sidestepRoom(V p,V side,int h)const{
		double usable[2]{};
		for(int k=0;k<2;k++){
			V dir=side*(k?1.:-1.);
			for(int a=1;a<=4;a++){
				V next=p+dir*(a*400);
				if(cell(next,h+2*a)==C_PIT || circle_hits_wall(live,cf.body_r,std::lround(next.x),std::lround(next.y)))break;
				usable[k]+=400;
			}
		}
		return (.65*std::max(usable[0],usable[1])+.35*std::min(usable[0],usable[1]))/1600.;
	}
	V recoveryGoal{};
	bool recoveryRoute=false,planCall=false;
	int lostSince=-1;
	// Price the full unarmed interval, including the time between a completed
	// channel and the catch. A wall can shield the channel while allowing the
	// returning weapon to pass. The enemy can still parry that return.
	double callExpense(V point,V drop,int travel)const{
		V displacement=point-drop;
		Dart returning;returning.st=D_CALL;returning.age=0;
		double remaining=displacement.len()-cf.catch_r;
		int flight=0;while(remaining>0 && flight<36){
			remaining-=dart_step_len(cf,returning);returning.age++;flight++;
		}
		double cost=cf.recall_pre+flight;
		if(cell(point,travel+cf.recall_pre)==C_PIT)return cost+160;
		const auto &e=actor[target];
		V enemy=e.path[0][std::min(H,travel+4)];
		double dist=(enemy-point).len();
		bool clear=los(point,enemy);
		double melee=std::max(0.,(dist-reach)/cf.run_v);
		if(memory[target].cd<cf.delay+travel+5 && clear && dist<5900)
			melee=std::min(melee,cf.dash_pre+2.+std::max(0.,(dist-4000)/cf.run_v));
		double threat=clip((14.-melee)/9.,0.,1.)*(clear?1.:.35);
		double firing=cf.throw_pre+std::max(0.,(dist-radius)/(.80*cf.dart_v));
		double lock=std::max(0,e.freeAfter-travel);
		if(e.weapon[std::min(H,travel+7)] && clear){
			threat+=clip((cf.recall_pre+2.-firing-lock)/8.,0.,1.25);
			if(dist<5500)threat+=.22;
		}
		cost+=42*threat;
		V intercept=e.path[0][std::min<int>(H,travel+cf.recall_pre)];
		if(e.weapon[H] && swept(drop-intercept,point-intercept)<reach && los(drop,intercept))
			cost+=28*clip((4600.-(intercept-drop).len())/3300.,.2,1.);
		return cost;
	}
	int recoveryDestination(const Obs &o,const std::vector<int>& dist){
		recoveryRoute=false;
		if(n!=2 || target<0 || o.my_dart().st!=D_GROUND)return -1;
		V drop=pos(o.my_dart());double best=1e20;int dest=-1;
		auto consider=[&](V point,bool pickup){
			int id=index(point);if(id<0 || dist[id]<0 || cell(point)==C_PIT ||
				circle_hits_wall(live,cf.body_r,std::lround(point.x),std::lround(point.y)))return;
			double separation=(point-me).len();
			double travel=std::max(dist[id]*(CELL*.10/cf.run_v),separation/cf.run_v);
			if(separation<3800 && !o.me().cd && los(point,me)){
				double dash=cf.dash_pre+cf.dash_t+std::abs(separation-cf.dash_t*cf.dash_v)/cf.run_v+2.;
				if(pickup && separation>1950 && separation<3200)dash-=2.;
				travel=std::min(travel,dash);
			}
			if(!pickup && separation<650)travel=0;
			if(travel>best+8 || cell(point,int(travel)+3)==C_PIT)return;
			auto &e=actor[target];V q=e.path[0][std::min<int>(H,travel+2)];
			double proximity=(q-point).len(),cost=travel;
			if(pickup){
				if(e.weapon[std::min<int>(H,travel+2)] && los(point,q)){
					double lock=clip((travel+3-e.freeAfter)/7.,0.,1.);
					cost+=30*lock*clip((3750-proximity)/1850.,0.,1.75);
				}
				cost+=.0015*(point-drop).len();
			}else cost+=callExpense(point,drop,std::lround(travel));
			// A pickup inside an armed defender's reach costs extra once its swing recovers.
			if(pickup && e.armed && travel+2>e.freeAfter && los(point,q)){
				double control=clip((3250-proximity)/1400.,0.,1.5);
				double ready=clip((travel+2-e.freeAfter)/6.,0.,1.);
				cost+=32*control*ready;
			}
			if(cost>=best)return;
			best=cost;dest=id;recoveryGoal=point;planCall=!pickup;
		};
		consider(me,false);
		for(int j=0;j<int(dist.size());j++)if(dist[j]>=0 && border[j]){
			V p{double(cell_center(j%live.nx)),double(cell_center(j/live.nx))};
			if((p-me).len()<6400)consider(p,false);
		}
		consider(drop,true);
		for(double fraction:{.65,.94})for(V dir:dirs)consider(drop+dir*(fraction*cf.pick_r),true);
		if(dest>=0){
			recoveryRoute=true;seekPickup=!planCall;pickupPoint=recoveryGoal;
		}
		return dest;
	}
	void navigate(const Obs &o){
		bool ground=o.my_dart().st==D_GROUND;
		bool newDrop=ground && (t==0 || histD[(t-1)%HISTORY].st!=D_GROUND);
		if(n==2 && ground){if(lostSince<0)lostSince=t;}
		else if(o.my_dart().st==D_HAND){lostSince=-1;recoveryRoute=false;}
		if(!nav.empty() && t%(ground && n==2?4:9)!=0 && !newDrop)return;
		int w=live.nx,start=index(me);
		if(start<0 || !border[start]){
			double bestDist=1e20;
			for(int j=0;j<(int)border.size();j++)if(border[j]){
				V p{double(cell_center(j%w)),double(cell_center(j/w))};double d=(p-me).len();
				if(d<bestDist){start=j;bestDist=d;}
			}
		}
		auto dist=routeFrom(start);pickPlan(o,dist);
		if(n==2 && ground){
			int next=recoveryDestination(o,dist);
			if(next>=0){goal=recoveryGoal;nav=routeFrom(next);return;}
		}
		double best=-1e30;int idx=-1;
		for(int j=0;j<(int)dist.size();j++){
			if(dist[j]<0 || border[j]==0)continue;
			V p{double(cell_center(j%w)),double(cell_center(j/w))};
			double central=(p-home).len();
			double urgency=clip((t+75.)/200.,.50,1.);
			double val=-.28*central+.28*std::min(border[j],4)*CELL+permanent[j]*(aliveEnemies>=2?85+10*crowdActivity:95)*urgency;
			int fall=wave_fall_step(cf,live.w[j]);
			if(fall>=0)val-=clip(145-(fall-t),0,160)*47;
			if(target>=0 && aliveEnemies==1 && t>cf.col_start-130 && live.w[j]>=0){
				int theirs=index(actor[target].path[0][0]);
				if(theirs>=0 && live.w[theirs]<0)val-=std::min(1800.,(t-cf.col_start+130)*24.);
			}
			if(aliveEnemies==1 && target>=0){
				int theirs=index(actor[target].oldpos);
				bool contested=theirs>=0 && live.w[theirs]<0;
				double pressure=clip((t-cf.col_start+190)/130.,.12,1.);
				if(live.w[j]>=0){
					double time=wave_fall_step(cf,live.w[j])-t;
					val-=2200*(contested?1.0:.58)*pressure*clip((360.-time)/215.,.25,1.);
				}
			}
			if(target>=0 && refuge[j]>=0 && o.my_dart().st==D_HAND){
				int enemyId=index(actor[target].oldpos);
				if(enemyId>=0 && refuge[enemyId]>=0){
					double lead=clip((refuge[enemyId]+15)/95.,0,1.);
					double deadline=clip((t-cf.col_start+150)/170.,.08,1.);
					double exposure=clip((refuge[j]-(16+40*lead))/70.,0.,1.8);
					val-=2400*exposure*(deadline+.37*(1.-lead));
				}
			}
			if(live.c[j]==C_GRASS && live.w[j]<0){
				double d=target<0?14000:(actor[target].oldpos-p).len();
				double safe=clip((d-2700)/3000.,.17,1.);
				val+=(2300+5500*clip((coverCount[j]-3.)/16.,0.,1.))*safe;
			}
			if(live.c[j]==C_GRASS)val+=aliveEnemies>=2?4050-950*crowdActivity:2100;
			val-=dist[j]*CELL*.025;
			if(target>=0){
				double d=(p-actor[target].path[0][0]).len();
				if(o.my_dart().st==D_GROUND && seekPickup)d=(p-pos(o.my_dart())).len(),val-=d*.85;
				else{
					double ideal=aliveEnemies>=2?7800:(actor[target].armed?7200:4900);
					val-=std::abs(d-ideal)*.53;
					if(t>100){
						V away=(p-actor[target].path[0][0]).unit();
						if(cell(p+away*2700,40)==C_PIT)val-=420;
					}
					if(aliveEnemies>=2)for(int k=0;k<n;k++)if(actor[k].valid&&actor[k].enemy && k!=target)
						val-=std::max(0.,4700-(p-actor[k].path[0][0]).len())*.8;
				}
			}
			if(aliveEnemies>=2){
				for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
					const auto &e=actor[k];
					double d=(p-e.path[0][0]).len();
					bool cover=(live.c[j]==C_GRASS && o.me().expose<12 && d>cf.see_r+400);
					double danger=std::max(0.,7100-d)*.60+clip(nearestOther[k]+500-d,0,3800)*.59;
					bool shield=!los(p,e.path[0][0]) && !e.hidden;
					if(shield)danger*=.45;
					if(e.armed && !cover && los(p,e.oldpos))val-=clip((7700-d)/2500.,0.,1.)*1050*attention[k][s];
					if(e.armed && !cover)val-=danger*(1+.32*crowdActivity)*1.4;
					else val-=danger*.30;
				}
			}
			if(aliveEnemies>=2){
				val-=exposureToCrowd(p,6,o)*1088;
				double opp=0;
				for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy && nearestOther[k]<5200){
					double d=(p-actor[k].path[0][0]).len();
					if(d>3500 && d<7800 && los(p,actor[k].path[0][0]))
						opp=std::max(opp,1350*(1-std::abs(d-5450)/3000));
				}
				double flank=0;
				for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy)
					flank=std::max(flank,flankScore(p,k));
				val+=150*flank;
				val+=opp*(1.-.93*crowdActivity);
				if(live.w[j]>=0)val-=1900*clip((240.-(wave_fall_step(cf,live.w[j])-t))/120.,0.,1.);
			}
			if(ground){
				if(seekPickup)val-=1.35*(p-pickupPoint).len();
				else val-=2550*channelSite(p,6)+.16*(p-me).len();
			}else if(target>=0 && o.my_dart().st==D_HAND && o.d[target].st==D_GROUND){
				V mark=pos(o.d[target]),owner=actor[target].path[0][4];
				double contest=clip(((owner-mark).len()-1150)/2300.,0.,1.);
				double reachIt=clip((6300-(me-mark).len())/2500.,0.,1.);
				double cover=clip((5000-(p-mark).len())/2500.,0.,1.);
				double standoff=clip(((p-owner).len()-1700)/1300.,0.,1.);
				val+=1800*contest*reachIt*cover*standoff;
			}
			if(n==2 && target>=0 && !actor[target].hidden && actor[target].armed && o.my_dart().st==D_HAND){
				V enemy=actor[target].oldpos,delta=p-enemy;
				double range=delta.len();
				if(range<8100 && range>2400 && los(p,enemy) && (live.c[j]!=C_GRASS || range<cf.see_r)){
					double room=sidestepRoom(p,delta.unit().side(),std::min(25,dist[j]/5));
					double urgency=clip((range-2300)/1700.,0.,1.)*clip((8100-range)/2300.,0.,1.);
					val-=2600*(1.-room)*urgency;
				}
			}
			if(n==2 && target>=0 && o.my_dart().st==D_HAND && narrowCore>0){
				const auto &e=actor[target];int theirs=index(e.oldpos);
				double reserve=live.w[j]<0?1.:refuge[j]<0?0.:clip(1.-refuge[j]/55.,0.,1.);
				double late=clip((t+55.)/160.,.35,1.);
				double advantage=theirs>=0 && live.w[theirs]>=0?1.:.52;
				V toward=(e.oldpos-p).unit();double backing=0;
				for(double side:{-.48,0.,.48}){
					V away=(toward+toward.side()*side).unit()*(-1.);
					int landing=cell(p+away*kickTravel,55);
					backing+=landing==C_PIT?0.:1./3;
				}
				double robust=clip(permanent[j]/24.,0.,1.);
				val+=3600*narrowCore*late*(reserve*(.54+.46*robust)*advantage+.34*backing);
				if(live.w[j]<0 && theirs>=0 && live.w[theirs]>=0){
					double distance=(p-e.oldpos).len();
					val+=3600*.22*narrowCore*clip((distance-3250)/1800.,0.,1.);
				}
			}
			if(val>best){best=val;idx=j;goal=p;}
		}
		if(idx>=0)nav=routeFrom(idx);
		else{nav.clear();goal=home;}
	}
	double navigation(V p) const{
		int j=index(p);
		double d=(p-goal).len();
		if(j>=0 && !nav.empty() && nav[j]>=0){
			V center{double(cell_center(j%live.nx)),double(cell_center(j/live.nx))};
			d=std::max(0.,nav[j]*CELL*.1+(p-center).dot((center-goal).unit()));
		}
		return -d;
	}
	// Terrain checked at each tick under the appropriate movement state.
	struct Body {i64 x,y,vx,vy;};
	void move(Body &b,V v,bool set=false) const{
		i64 dx=std::lround(v.x)-b.vx,dy=std::lround(v.y)-b.vy;
		if(!set)cap_len(dx,dy,cf.acc);
		b.vx+=dx;b.vy+=dy;
		move_body(live,cf.body_r,b.x,b.y,b.vx,b.vy);
	}
	struct Plan {Action a; double score=-1e20;};
	V stunEnd(const Player &p) const{
		Body b{p.x,p.y,p.vx,p.vy};
		for(int z=0;z<p.timer;z++){
			move_body(live,cf.body_r,b.x,b.y,b.vx,b.vy);
			b.vx=rdiv(b.vx*cf.kick_keep,1000);b.vy=rdiv(b.vy*cf.kick_keep,1000);
		}
		return pos(b);
	}
	// Score each attack policy against the next observation that actually
	// arrives, separately for an armed or empty-handed opponent.
	// Estimate when an empty hand can recover its weapon. For a flying
	// boomerang follow both legs from its actual age and remaining range.
	double recoveryTime(const Game &g,int k) const{
		const Player &p=g.p[k];Dart d=g.d[k];V owner=pos(p);
		if(d.st==D_HAND && p.st!=S_THROW)return 0;
		if(p.st==S_THROW && d.st==D_HAND)return 26;
		double gap=(pos(d)-owner).len();
		if(d.st==D_GROUND){
			double walk=std::max(0.,gap-cf.pick_r)/cf.run_v;
			if(!p.cd && gap>1950 && los(owner,pos(d)))walk=std::min(walk,cf.dash_pre+cf.dash_t+std::abs(gap-cf.dash_t*cf.dash_v)/cf.run_v);
			if(!los(owner,pos(d)) || cell((pos(d)+owner)*.5)==C_PIT)walk+=5;
			return std::min(walk,cf.recall_pre+gap/cf.recall_v+4.);
		}
		if(d.st==D_RISE)return p.timer+gap/cf.recall_v+4.;
		if(!dart_flying(d.st))return 30;
		V point=pos(d);
		int h=0;
		if(d.st==D_OUT){
			while(d.left>0 && h<27){
				int step=std::min<i64>(d.left,dart_step_len(cf,d));
				point=point+vel(d)*(.001*step);d.left-=step;d.age++;h++;
			}
			d.st=D_BACK;d.age=0;
		}
		double left=(point-owner).len()-cf.catch_r;
		while(left>0 && h<36){left-=dart_step_len(cf,d);h++;d.age++;}
		return h;
	}
	double weaponBalance(const Game &g) const{
		if(!g.p[s].alive)return 0;
		if(aliveEnemies>=2){
			double danger=0,opportunity=0,ours=recoveryTime(g,s);
			for(int k=0;k<n;k++)if(k!=s && g.p[k].alive && actor[k].enemy){
				double dist=(pos(g.p[s])-pos(g.p[k])).len();
				double contact=clip((9000-dist)/4800.,.08,1.);
				double margin=clip((recoveryTime(g,k)-ours)/12.,-1.4,1.4);
				danger=std::max(danger,-margin*contact*(.62+.38*attention[k][s]));
				opportunity=std::max(opportunity,margin*contact);
			}
			return .60*opportunity-1.15*danger;
		}
		if(!g.p[target].alive)return 0;
		double distance=(pos(g.p[s])-pos(g.p[target])).len();
		double urgency=clip((9500-distance)/5700.,.18,1.);
		double ours=recoveryTime(g,s),theirs=recoveryTime(g,target);
		double differential=clip((ours-theirs)/12.,-1.,1.);
		return -urgency*(differential+.35*(std::min(ours,24.)-std::min(theirs,24.))/24.);
	}
	enum Contact { NoContact, EnemyParry, DartClash };
	int contactFrame=-1,parries=0;
	Contact contact=NoContact;
	V stoppedDart{};
	void noticeContact(const Obs &o){
		if(n!=2 || !t)return;
		const Dart &before=histD[(t-1)%HISTORY],&after=o.my_dart();
		if(!dart_flying(before.st) || after.st!=D_GROUND)return;
		V a=pos(before),end=pos(after),v;
		double distance=dart_step_len(cf,before);
		if(before.st==D_OUT)v=vel(before)*(.001*std::min<double>(before.left,distance));
		else v=(me-a).unit()*std::min(distance,(me-a).len());
		i64 wx,wy;
		if((before.st!=D_CALL || !cf.recall_wall) && seg_wall(live,before.x,before.y,
			std::lround(a.x+v.x),std::lround(a.y+v.y),wx,wy) && (V{double(wx),double(wy)}-end).len()<4)return;
		contactFrame=t;stoppedDart=end;
		// A stationary dart at its turning point may also have clashed.
		contact=(end-a).len()<1 && distance>2?EnemyParry:DartClash;
		if(contact==EnemyParry)parries++;
	}
	void restoreContact(Game &g,int frame) const{
		if(n!=2 || frame!=contactFrame)return;
		int k=1-s;auto &p=g.p[k];auto &d=g.d[k];V q=pos(p);
		if(contact==EnemyParry){
			V offset=q-stoppedDart;
			if(offset.len()>reach){
				V possible=stoppedDart+offset.unit()*(reach-40.);
				if(cell(possible,frame-t)!=C_PIT && !circle_hits_wall(live,cf.body_r,possible.x,possible.y)){
					p.x=std::lround(possible.x);p.y=std::lround(possible.y);
				}
			}
			p.st=S_SLASHED;p.timer=cf.slash_post;p.vx=p.vy=0;
			d.st=D_HAND;d.x=p.x;d.y=p.y;
		}else if(contact==DartClash){
			V offset=pos(d)-stoppedDart;
			V drop=stoppedDart+offset.unit()*std::min<double>(offset.len(),cf.dart_r*1.75);
			d.x=std::lround(drop.x);d.y=std::lround(drop.y);d.left=d.age=d.vx=d.vy=0;
			d.st=(drop-q).len()<=cf.pick_r?D_HAND:D_GROUND;
			if(d.st==D_HAND){d.x=p.x;d.y=p.y;}
		}
	}
	struct Response {
		int frame=-1,category=0;
		Player next[5];
		double skill[2][5]{};
	};
	Response response[MAXP];
	void ratePolicies(const Obs &o,int k,int frame){
		auto &r=response[k];
		if(r.frame!=frame || !o.p[k].vis)return;
		const auto &actual=o.p[k];double quality[5],mean=0;
		for(int m=0;m<5;m++){
			const auto &p=r.next[m];double miss=(pos(p)-pos(actual)).len();
			quality[m]=1./(1.+miss*miss/(275.*275.));
			if(p.st!=actual.st)quality[m]*=.16;
			if(actual.st==S_THROW || actual.st==S_DASH){
				V da{(p.ax-actual.ax)*.001,(p.ay-actual.ay)*.001};
				quality[m]*=clip(1.-.52*da.len(),.05,1.);
			}
			mean+=quality[m]/5.;
		}
		for(int m=0;m<5;m++)
			r.skill[r.category][m]=.94*r.skill[r.category][m]+.06*(quality[m]-mean);
	}
	struct PolicyNode {short f,cut,l,r;};
	inline static PolicyNode policyTree[2895] = {};
	inline static constexpr char16_t policyTreeData[] =
u"丏䷳䷴侯䷳惬䷵予䷴䷳䷶乫丐弡䷷为丐岈䷸丛䷳坺䷹丂丐呚䷺䷻䷲䷳䷳䷳䷻一䷼丁三䷳䷽一䷿下䷾䷿䷲䷳䷴䷳䷲䷳䷵䷳䷲䷳䷶䷳䷲䷳䷷䷳䷸䷳七丒丒䷹丄下䷾亚丅丈下孿丆万䷲䷳䷸䷳䷲䷳䷹䷳丑䷸三上䷲䷳䷺䷳䷲䷳䷻䷳䷾䷳丌丏丐姌不与䷲䷳䷼䷳䷲䷳䷽䷳䷿䴦丐丑䷲䷳䷾䷳䷲䷳䷿䷳䷺䷷专业䷼䷻且丗万䄀丕世䷲䷳一䷳䷲䷳丁䷳䷶䷵丘丙䷲䷳丂䷳䷲䷳七䷳䷲䷳丄䷳下嫩东中䷳岓丝两三䳳丞丟䷲䷳丅䷳䷳害丠丣丌儁両丢䷲䷳丆䷳䷲䷳万䷳䷲䷳丈䷳䷺䷳严丬丐嶆並丩䷾亅丧丨䷲䷳三䷳䷲䷳上䷳一交个丫䷲䷳下䷳䷲䷳丌䷳䷲䷳不䷳七䨭丮丯䷲䷳与䷳"
u"䷼䷳丰丵䷶䷷丱临丑䷹串丳䷲䷳丏䷳䷲䷳丐䷳䷲䷳丑䷳与䷳丶丹专䷸丷丸䷲䷳丒䷳䷲䷳专䷳䷲䷳且䷳䷸䷳主乔䷺䷳丼乏䷻䷷丽乌专䷹举久下幊丿乂丐恔乀乁䷲䷳丕䷳䷲䷳世䷳下怹乃乄䷲䷳丗䷳䷲䷳丘䷳丐悮乆义丑䷸乇么䷲䷳丙䷳䷲䷳业䷳䷾乬乊之䷲䷳丛䷳䷲䷳东䷳丐憕乍乎䷲䷳丝䷳䷲䷳丞䷳䷺䷴乐乑䷲䷳丟䷳䷹䷸乒乓䷲䷳丠䷳䷲䷳両䷳与䷳乕乤䷶䷳乖九万喤乗乚三䷳乘乙䷲䷳丢䷳䷲䷳丣䷳丐戭乛乜䷲䷳两䷳䷲䷳严䷳三乒乞乣万奘也乢下嗄习乡䷲䷳並䷳䷲䷳丧䷳䷲䷳丨䷳䷲䷳丩䷳七䰏乥书䷲䷳个䷳䷿乪乧乪䷺䷹乨乩䷲䷳丫䷳䷲䷳丬䷳䷲䷳中䷳"
u"䷽倠乬亁䷳姜乭买䷾伻乮乯䷲䷳丮䷳䷲䷳丯䷳䷾伙乱乶䷵䷵乲乳䷲䷳丰䷳且䷹乴乵䷲䷳丱䷳䷲䷳串䷳丐帧乷乼䷳容乸乹䷲䷳丳䷳丕䷷乺乻䷲䷳临䷳䷲䷳丵䷳一仉乽亀䷸䷳乾乿䷲䷳丶䷳䷲䷳丷䷳䷲䷳丸䷳䷳宋亂亇䷶丂亃了三䱅亄亅䷲䷳丹䷳䷲䷳为䷳䷲䷳主䷳䷲䷳丼䷳丐戈争伊丐幀亊仁丐崙事亠䷼䷺二亟丐岂亍五丌冘于亓䷶䷳亏互下四亐云䷲䷳丽䷳䷲䷳举䷳䷲䷳丿䷳䷲䷳乀䷳世䷶井亚丌傮亖亙丌俔亗亘䷲䷳乁䷳䷲䷳乂䷳䷲䷳乃䷳一䶨些亜䷲䷳乄䷳丐峯亝亞䷲䷳久䷳䷲䷳乆䷳䷲䷳乇䷳䷽䶳亡亪丐嵪亢亣䷲䷳么䷳䷿䵄交亩下塨亥亨一䷻亦产䷲䷳义䷳"
u"䷲䷳乊䷳䷲䷳之䷳䷲䷳乌䷳丑䷸享亴丒䷸京亯丒䷵亭亮䷲䷳乍䷳䷲䷳乎䷳䷳抗亰亳䷽丈亱亲䷲䷳乏䷳䷲䷳乐䷳䷲䷳乑䷳丐巋亵亼䷽䷿亶亹专䷸亷亸䷲䷳乒䷳䷲䷳乓䷳一䷂人亻䷲䷳乔䷳䷲䷳乕䷳䷳拲亽什丐帇亾亿䷲䷳乖䷳䷲䷳乗䷳䷲䷳乘䷳䷸䷳仂任䷳戃仃仜䷽䷎仄仍䷾乒仅仆䷲䷳乙䷳下墼仇今䷾仂仈仉䷲䷳乚䷳䷲䷳乛䷳下屦介仌䷲䷳乜䷳䷲䷳九䷳丐恌从仕丐彪仏仒䷽䷳仐仑䷲䷳乞䷳䷲䷳也䷳䷽丐仓仔䷲䷳习䷳䷲䷳乡䷳专䷸他仙一亵仗付䷲䷳乢䷳䷲䷳乣䷳䷾仚仚仛䷲䷳乤䷳䷲䷳乥䷳下夶仝们丌侙仞以专䷸仟仢䷽丅仠仡䷲䷳书䷳䷲䷳乧䷳丒䷸代令"
u"䷲䷳乨䷳䷲䷳乩䷳䷾乥仦仩丑䷸仧仨䷲䷳乪䷳䷲䷳乫䷳丐廖仪仫䷲䷳乬䷳䷲䷳乭䷳且䷸仭仴丌丕仮仱下寰仯仰䷲䷳乮䷳䷲䷳乯䷳䷽䷭仲仳䷲䷳买䷳䷲䷳乱䷳䷾丑仵仸丑䷸件价䷲䷳乲䷳䷲䷳乳䷳专䷵仹仺䷲䷳乴䷳䷲䷳乵䷳䷼䷴仼伃䷿䷥份伂䷾买仾仿䷲䷳乶䷳䷳憋伀企䷲䷳乷䷳䷲䷳乸䷳䷲䷳乹䷳丁䷳伄伉䷾䷳伅伆䷲䷳乺䷳䷺䷳伇伈䷲䷳乻䷳䷲䷳乼䷳䷲䷳乽䷳䷸䷳伋侈下喑伌佉䷾书伍伪丒䷷伎伛世䷵伏伔丐摹伐休䷲䷳乾䷳丌唜伒伓䷲䷳乿䷳䷲䷳亀䷳一䷯伕优䷾䷳伖众䷲䷳亁䷳䷲䷳亂䷳䷾䷳伙会䷲䷳亃䷳䷲䷳亄䷳䷽久伜伣一䷛伝传丌儆伞伟䷲䷳亅䷳"
u"䷲䷳了䷳丐棬伡伢䷲䷳亇䷳䷲䷳予䷳丌亠伤伧䷾丣伥伦䷲䷳争䷳䷲䷳亊䷳丐椸伨伩䷲䷳事䷳䷲䷳二䷳丌俰伫伺丑䷷伬伳一䷚伭估丌䞢伮伯䷲䷳亍䷳䷲䷳于䷳丌䟫伱伲䷲䷳亏䷳䷲䷳亐䷳䷽乒伴伷丌䛩伵伶䷲䷳云䷳䷲䷳互䷳䷾佨伸伹䷲䷳亓䷳䷲䷳五䷳一乙伻佂世䷹似伿丌劈伽伾䷲䷳井䷳䷲䷳亖䷳下决佀佁䷲䷳亗䷳䷲䷳亘䷳丐昧佃但世䷸佄佅䷲䷳亙䷳䷲䷳亚䷳下倮佇佈䷲䷳些䷳䷲䷳亜䷳䷶䷳佊佩䷳棨佋佚䷾亭佌体下山位佐䷳暊低住䷲䷳亝䷳䷲䷳亞䷳一䷭佑佒䷲䷳亟䷳䷲䷳亠䷳且䷸佔佗丌䵦何佖䷲䷳亡䷳䷲䷳亢䷳世䷹佘余䷲䷳亣䷳䷲䷳交䷳丕䷹佛佢"
u"世䷸作佟丐槛佝佞䷲䷳亥䷳䷲䷳亦䷳下夒你佡䷲䷳产䷳䷲䷳亨䷳丌䰃佣佦丌䮰佤佥䷲䷳亩䷳䷲䷳亪䷳䷿䵜佧佨䷲䷳享䷳䷲䷳京䷳丑䷹佪佹䷽丵佫佲下媨佬佯世䷷佭佮䷲䷳亭䷳䷲䷳亮䷳世䷹佰佱䷲䷳亯䷳䷲䷳亰䷳䷴䷶佳佶䷳熅佴併䷲䷳亱䷳䷲䷳亲䷳䷵䷵佷佸䷲䷳亳䷳䷲䷳亴䷳䷴䷳佺侁丌䷳佻佾䷳渶佼佽䷲䷳亵䷳䷲䷳亶䷳䷳楁使侀䷲䷳亷䷳䷲䷳亸䷳䷽伬侂侅丂侽侃侄䷲䷳亹䷳䷲䷳人䷳䷳槣來侇䷲䷳亻䷳䷲䷳亼䷳三侍侉侤䷴䷳侊依䷸䷵例侒丈䒂侌侍䷲䷳亽䷳与婁侎侑与仔侏侐䷲䷳亾䷳䷲䷳亿䷳䷲䷳什䷳䷾乆侓侘万嗖侔侗䷶䷳侕侖䷲䷳仁䷳䷲䷳仂䷳"
u"䷲䷳仃䷳与䷳侙侜万嬚侚供䷲䷳仄䷳䷲䷳仅䷳䷲䷳仆䷳䷸䷵侞侟䷲䷳仇䷳䷵䷹侠侣丐朧価侢䷲䷳仈䷳䷲䷳仉䷳䷲䷳今䷳下彖侥侬万倻侦侧䷲䷳介䷳䷾䷳侨侩䷲䷳仌䷳丈䩪侪侫䷲䷳仍䷳䷲䷳从䷳丌仃侭侮䷲䷳仏䷳䷲䷳仐䷳不䷳侰僕䷷䷵侱倔丁俉侲個䷳失侳俌䷳坑侴促下咏侵侼䷺䷹侶侻䷳噥侷侺丐吞侸侹䷲䷳仑䷳䷲䷳仒䷳䷲䷳仓䷳䷲䷳仔䷳䷳唌侽侾䷲䷳仕䷳䷶䷳便係一䵬俀俁䷲䷳他䷳䷲䷳仗䷳䷲䷳付䷳䷻丂俄俋䷼丂俅俊䷽䷳俆俉䷺䷴俇俈䷲䷳仙䷳䷲䷳仚䷳䷲䷳仛䷳䷲䷳仜䷳䷲䷳仝䷳七䰑俍俬䷼丄俎保䷽䵼俏俖䷿䴂俐俓丏楍俑俒䷲䷳仞䷳䷲䷳仟䷳"
u"丌䯤俔俕䷲䷳仠䷳䷲䷳仡䷳䷾仆俗俚䷾丏俘俙䷲䷳仢䷳䷲䷳代䷳专䷵俛俜䷲䷳令䷳䷲䷳以䷳丐徫俞俥䷻七俟俢䷶䷴俠信䷲䷳仦䷳䷲䷳仧䷳䷳幡俣俤䷲䷳仨䷳䷲䷳仩䷳丕䷹俦俩丌䢜俧俨䷲䷳仪䷳䷲䷳仫䷳丄䷕俪俫䷲䷳们䷳䷲䷳仭䷳丐忴俭俼与䷳修俵一䷲俯俲䷿䴈俰俱䷲䷳仮䷳䷲䷳仯䷳䷾乡俳俴䷲䷳仰䷳䷲䷳仱䷳䷶䷳俶俹䷼丂俷俸䷲䷳仲䷳䷲䷳仳䷳䷾䷳俺俻䷲䷳仴䷳䷲䷳仵䷳䷾今俽倄䷽䷄俾倁上䷳俿倀䷲䷳件䷳䷲䷳价䷳䷽並倂倃䷲䷳仸䷳䷲䷳仹䷳与侵倅倈专䷵倆倇䷲䷳仺䷳䷲䷳任䷳一䷿倉倊䷲䷳仼䷳䷲䷳份䷳䷽伃倌倏䷶丅倍倎䷲䷳仾䷳䷲䷳仿䷳"
u"丐嬩倐倓䷿䳽們倒䷲䷳伀䷳䷲䷳企䷳䷲䷳伂䷳丐彫倕偺丁䷳倖偑䷽䷳倗倶䷶䷳倘倧䷸䷳候倠䷼丂倚倝一䷑倛倜䷲䷳伃䷳䷲䷳伄䷳䷼丅倞借䷲䷳伅䷳䷲䷳伆䷳䷸䷴倡値丏惔倢倣䷲䷳伇䷳䷲䷳伈䷳丑䷹倥倦䷲䷳伉䷳䷲䷳伊䷳与䷳倨倯䷵䷳倩倬䷼丄倪倫䷲䷳伋䷳䷲䷳伌䷳䷾佪倭倮䷲䷳伍䷳䷲䷳伎䷳丐嫐倰倳䷳嚗倱倲䷲䷳伏䷳䷲䷳伐䷳丑䷸倴倵䷲䷳休䷳䷲䷳伒䷳䷶䷳倷偄与䷳倸倿䷻䷵倹值䷿䶓债倻䷲䷳伓䷳䷲䷳伔䷳䷿䵖倽倾䷲䷳伕䷳䷲䷳伖䷳丒䷶偀偃丅掐偁偂䷲䷳众䷳䷲䷳优䷳䷲䷳伙䷳丐媅偅偊䷹䷹偆偉䷳嘏假偈䷲䷳会䷳䷲䷳伛䷳䷲䷳伜䷳丑䷸偋偎"
u"三䲊偌偍䷲䷳伝䷳䷲䷳伞䷳䷺䷵偏偐䷲䷳伟䷳䷲䷳传䷳䷳墕偒健䷽䷳偓做䷶丅偔偙一云偕偘万伳偖偗䷲䷳伡䷳䷲䷳伢䷳䷲䷳伣䷳䷲䷳伤䷳䷽佄偛偞䷾侇停偝䷲䷳伥䷳䷲䷳伦䷳䷳嘱偟偢䷸䷴偠偡䷲䷳伧䷳䷲䷳伨䷳䷿䷪偣偤䷲䷳伩䷳䷲䷳伪䷳䷽佈偦偳七䩒偧偬䷼丅偨偫丅岅偩偪䷲䷳伫䷳䷲䷳伬䷳䷲䷳伭䷳丁俆偭偰䷾俞偮偯䷲䷳伮䷳䷲䷳伯䷳䷵䷹偱偲䷲䷳估䷳䷲䷳伱䷳丐寨側偷䷳婶偵偶䷲䷳伲䷳䷲䷳伳䷳丁儝偸偹䷲䷳伴䷳䷲䷳伵䷳䷷䷶偻傪䷴䷳偼傛丐戂偽傌䷹䷹偾傅专䷵偿傂䷾京傀傁䷲䷳伶䷳䷲䷳伷䷳丑䷸傃傄䷲䷳伸䷳䷲䷳伹䷳七䩻傆傉丄䶬傇傈"
u"䷲䷳伺䷳䷲䷳伻䷳䷸䷳傊傋䷲䷳似䷳䷲䷳伽䷳䷼丁傍傔丐搩傎傑一䷳傏傐䷲䷳伾䷳䷲䷳伿䷳䷼䷶傒傓䷲䷳佀䷳䷲䷳佁䷳䷻䷳傕傘丅徠傖傗䷲䷳佂䷳䷲䷳佃䷳䷹䷹備傚䷲䷳佄䷳䷲䷳佅䷳丁兑傜傩䷾佩傝傤丂䲤傞傡丈䷳傟傠䷲䷳但䷳䷲䷳佇䷳䷵䷵傢傣䷲䷳佈䷳䷲䷳佉䷳一䶉傥傦䷲䷳佊䷳一乡傧储䷲䷳佋䷳䷲䷳佌䷳䷲䷳位䷳䷾乨傫傾专䷸催傳专䷶傭傲一䵹傮傯䷲䷳低䷳丕䷸傰傱䷲䷳住䷳䷲䷳佐䷳䷲䷳佑䷳䷸䷳傴傷丕䷹債傶䷲䷳佒䷳䷲䷳体䷳䷼䷴傸傻丕䷹傹傺䷲䷳佔䷳䷲䷳何䷳丈坽傼傽䷲䷳佖䷳䷲䷳佗䷳丐撧傿僊丕䷸僀僅䷸䷵僁僄专䷸僂僃䷲䷳佘䷳"
u"䷲䷳余䷳䷲䷳佚䷳与䷳僆僉一䷳僇僈䷲䷳佛䷳䷲䷳作䷳䷲䷳佝䷳䷽䷜僋僎丕䷷僌働䷲䷳佞䷳䷲䷳佟䷳䷾仂像僒一乃僐僑䷲䷳你䷳䷲䷳佡䷳上东僓僔䷲䷳佢䷳䷲䷳佣䷳䷷䷵僖內䷼䷵僗儨丐嵘僘僷专䷹僙僦专䷶僚僣䷽丅僛僢丐嫮僜僟䷽䶐僝僞䷲䷳佤䷳䷲䷳佥䷳且䷷僠僡䷲䷳佦䷳䷲䷳佧䷳䷲䷳佨䷳䷶䷳僤僥䷲䷳佩䷳䷲䷳佪䷳丒䷶僧僮丒䷳僨僩䷲䷳佫䷳䷿䴂僪僫䷲䷳佬䷳一丒僬僭䷲䷳佭䷳䷲䷳佮䷳一䶑僯僲䷽䷄僰僱䷲䷳佯䷳䷲䷳佰䷳一䷶僳僴䷲䷳佱䷳丆䷗僵僶䷲䷳佲䷳䷲䷳佳䷳䷾中僸儉丕䷸價儂丕䷶僺僿专䷷僻僼䷲䷳佴䷳丐惒僽僾䷲䷳併䷳䷲䷳佶䷳"
u"䷶䷳儀儁䷲䷳佷䷳䷲䷳佸䷳䷽䷳儃儈且䷸億儅䷲䷳佹䷳䷾䷵儆儇䷲䷳佺䷳䷲䷳佻䷳䷲䷳佼䷳专䷹儊儙专䷶儋儒䷽䷈儌儏专䷵儍儎䷲䷳佽䷳䷲䷳佾䷳丈䷳儐儑䷲䷳使䷳䷲䷳侀䷳丑䷹儓儖䷶䷳儔儕䷲䷳侁䷳䷲䷳侂䷳丐慧儗儘䷲䷳侃䷳䷲䷳侄䷳䷽䷟儚儡䷾亣儛儞丆传儜儝䷲䷳侅䷳䷲䷳來䷳丐愤償儠䷲䷳侇䷳䷲䷳侈䷳丆䰿儢儥䷳忲儣儤䷲䷳侉䷳䷲䷳侊䷳一䷢儦儧䷲䷳例䷳䷲䷳侌䷳䷶䷳儩兔䷸䷳優儽丐扅儫儸七䫾儬儳䷳怺儭儰七䩾儮儯䷲䷳侍䷳䷲䷳侎䷳䷺䷸儱儲䷲䷳侏䷳䷲䷳侐䷳䷳奿儴儵䷲䷳侑䷳䷾亟儶儷䷲䷳侒䷳䷲䷳侓䷳䷻丄儹儼䷾京儺儻䷲䷳侔䷳"
u"䷲䷳侕䷳䷲䷳侖䷳专䷹儾光专䷶儿兄七䰝兀允䷲䷳侗䷳丐巙兂元䷲䷳侘䷳䷲䷳侙䷳丑䷹充先丆丽兆兇䷲䷳侚䷳䷲䷳供䷳䷲䷳侜䷳䷿䷳兊兏七䫇克兌䷲䷳依䷳丐恳免兎䷲䷳侞䷳䷲䷳侟䷳与侵児兓䷹䷶兑兒䷲䷳侠䷳䷲䷳価䷳䷲䷳侢䷳䷽仮兕兦丐庁兖兝䷻丁兗兜丐夺兘兙䷲䷳侣䷳䷽䷏党兛䷲䷳侤䷳䷲䷳侥䷳䷲䷳侦䷳丁俧兞入䷽䷹兟兢䷾乨兠兡䷲䷳侧䷳䷲䷳侨䷳丌亊兣兤䷲䷳侩䷳䷲䷳侪䷳䷲䷳侫䷳䷲䷳侬䷳三䯿全冗䷶䷳兩円丐愓兪兹万䢭八兮丑䷸公六䷲䷳侭䷳䷲䷳侮䷳丅怎兯兴䷵䷽兰关专䷹共兲䷲䷳侯䷳䷲䷳侰䷳䷲䷳侱䷳䷿东兵典䷳张其具䷲䷳侲䷳"
u"䷲䷳侳䷳䷲䷳侴䷳下恻兺冁丑䷸养兼䷲䷳侵䷳䷺䷳兽冀三䨦兾兿䷲䷳侶䷳䷲䷳侷䷳䷲䷳侸䷳下摂冂内䷵䷼冃冄䷲䷳侹䷳䷲䷳侺䷳䷲䷳侻䷳䷼七冇冖不䷽冈冓三䨯冉冎丑䷷冊冋䷲䷳侼䷳䷼一册再䷲䷳侽䷳䷲䷳侾䷳且䷷冏冐䷲䷳便䷳万䫝冑冒䷲䷳俀䷳䷲䷳俁䷳丕䷷冔冕䷲䷳係䷳䷲䷳促䷳䷲䷳俄䷳䷹䷷冘减䷳恧写冰䷵䷼冚冧䷸䷴军冢丒䷳农冟丐彄冝冞䷲䷳俅䷳䷲䷳俆䷳一䷳冠冡䷲䷳俇䷳䷲䷳俈䷳䷳峵冣冤䷲䷳俉䷳䷿䶏冥冦䷲䷳俊䷳䷲䷳俋䷳䷿䵢冨冩䷲䷳俌䷳丐幃冪冭丑䷹冫冬䷲䷳俍䷳䷲䷳俎䷳丕䷸冮冯䷲䷳俏䷳䷲䷳俐䷳一䷳冱净丐惤冲冹䷵䷽决冶"
u"丐弖冴况䷲䷳俑䷳䷲䷳俒䷳丅属冷冸䷲䷳俓䷳䷲䷳俔䷳世䷸冺冽不䷽冻冼䷲䷳俕䷳䷲䷳俖䷳䷳慽冾冿䷲䷳俗䷳䷲䷳俘䷳䷿䷆凁凈丐弅凂凅䷵䷶凃凄䷲䷳俙䷳䷲䷳俚䷳世䷹准凇䷲䷳俛䷳䷲䷳俜䷳丅婤凉凌丈䱷凊凋䷲䷳保䷳䷲䷳俞䷳䷳憬凍凎䷲䷳俟䷳䷲䷳俠䷳䷼丅凐凛䷵䷼凑凘三佒凒凗䷶䷵凓凖下嶸凔凕䷲䷳信䷳䷲䷳俢䷳䷲䷳俣䷳䷲䷳俤䷳丏巕凙凚䷲䷳俥䷳䷲䷳俦䷳䷳庱凜凝䷲䷳俧䷳下唽凞凟䷲䷳俨䷳䷲䷳俩䷳丅䷳凡卖丐徰凢剻䷴䷳凣剚丐崷凤列丏䷳凥刈䷳嘐処凫䷳只凧凨䷲䷳俪䷳䷳啈凩凪䷲䷳俫䷳䷲䷳俬䷳䷸䷳凬击丐尮凭凴䷾䷳凮凱丒䷹凯凰"
u"䷲䷳俭䷳䷲䷳修䷳丑䷹凲凳䷲䷳俯䷳䷲䷳俰䷳丐岮凵凸一䶶凶凷䷲䷳俱䷳䷲䷳俲䷳丐崄凹出䷲䷳俳䷳䷲䷳俴䷳䷶䷳凼刃䷼䷻函刀三䷳凾凿䷲䷳俵䷳䷲䷳俶䷳䷻䷳刁刂䷲䷳俷䷳䷲䷳俸䷳䷺䷷刄切三丸刅分䷲䷳俹䷳䷲䷳俺䷳䷲䷳俻䷳䷶䷳刉划世䷷刊刍䷳噭刋刌䷲䷳俼䷳䷲䷳俽䷳一䵻刎刏䷲䷳俾䷳丅䪒刐刑䷲䷳俿䷳䷲䷳倀䷳七䰀刓刔䷲䷳倁䷳䷳嚵刕刖䷲䷳倂䷳䷲䷳倃䷳䷳扟刘剉䷼䷳则券䷽䷦刚利一乿创刢一䷍刜刟一䴽初刞䷲䷳倄䷳䷲䷳倅䷳丐帽删刡䷲䷳倆䷳䷲䷳倇䷳世䷹刣刦下哮判別䷲䷳倈䷳䷲䷳倉䷳丑䷹刧刨䷲䷳倊䷳䷲䷳個䷳丐帐刪刱一䵫别刮"
u"丐嶰刬刭䷲䷳倌䷳䷲䷳倍䷳一乺刯到䷲䷳倎䷳䷲䷳倏䷳一䶋刲刵丌京刳刴䷲䷳倐䷳䷲䷳們䷳䷶䷳制刷䷲䷳倒䷳䷲䷳倓䷳丏䷳刹剆䷳屃刺刿与勮刻刾丐幫刼刽䷲䷳倔䷳䷲䷳倕䷳䷲䷳倖䷳䷼一剀剃䷶䷳剁剂䷲䷳倗䷳䷲䷳倘䷳七䪦剄剅䷲䷳候䷳䷲䷳倚䷳䷶䷵則剈䷲䷳倛䷳䷲䷳倜䷳丐嶨削前䷽䷞剋剌䷲䷳倝䷳䷲䷳倞䷳䷽乃剎剗䷸䷳剏剖丌剁剐剓丐帍剑剒䷲䷳借䷳䷲䷳倠䷳丑䷷剔剕䷲䷳倡䷳䷲䷳倢䷳䷲䷳倣䷳丐弎剘剙䷲䷳値䷳䷲䷳倥䷳䷽仦剛剬䷾佟剜剧不䷳剝剦䷵䷷剞剣丆䷳剟剢丁䱝剠剡䷲䷳倦䷳䷲䷳倧䷳䷲䷳倨䷳丁僛剤剥䷲䷳倩䷳䷲䷳倪䷳䷲䷳倫䷳"
u"䷳埂剨剩䷲䷳倬䷳丕䷹剪剫䷲䷳倭䷳䷲䷳倮䷳䷳娓剭剶䷳圩剮剳䷻䷺副割世䷹剰剱䷲䷳倯䷳䷲䷳倰䷳䷲䷳倱䷳与䷳剴創䷲䷳倲䷳䷲䷳倳䷳䷳寺剷剸䷲䷳倴䷳一乁剹剺䷲䷳倵䷳䷲䷳倶䷳䷸䷳剼匋下嚘剽勀䷹䷳剾劻䷾仐剿劜䷳朼劀劏䷾䷳劁劈世䷵劂劅丌卸劃劄䷲䷳倷䷳䷲䷳倸䷳一䷓劆劇䷲䷳倹䷳䷲䷳债䷳丌儉劉劌䷽丮劊劋䷲䷳倻䷳䷲䷳值䷳䷽主劍劎䷲䷳倽䷳䷲䷳倾䷳䷽丬劐劕下劚劑劔䷿买劒劓䷲䷳倿䷳䷲䷳偀䷳䷲䷳偁䷳丌佖劖劙一丏劗劘䷲䷳偂䷳䷲䷳偃䷳丐氋劚力䷲䷳偄䷳䷲䷳偅䷳丌䞦劝劬一丽办劥丕䷴功劢一䷆加务䷲䷳偆䷳䷲䷳假䷳丌䗈劣劤"
u"䷲䷳偈䷳䷲䷳偉䷳丌䚎劦助丕䷴劧动䷲䷳偊䷳䷲䷳偋䷳且䷸努劫䷲䷳偌䷳䷲䷳偍䷳丁䷳劭労一万劮励丌伐劯劰䷲䷳偎䷳䷲䷳偏䷳丐教劲劳䷲䷳偐䷳䷲䷳偑䷳丌䳆劵劸丂俒劶劷䷲䷳偒䷳䷲䷳偓䷳专䷸効劺䷲䷳偔䷳䷲䷳偕䷳䷷䷳劼势䷳报劽劾䷲䷳偖䷳䷲䷳偗䷳䷲䷳偘䷳䷶䷴勁勬丐櫐勂勝䷾仃勃勐䷳权勄勋下帠勅勈䷻䷳勆勇䷲䷳偙䷳䷲䷳做䷳丑䷹勉勊䷲䷳偛䷳䷲䷳停䷳丑䷹勌勍䷲䷳偝䷳丐棑勎勏䷲䷳偞䷳䷲䷳偟䷳䷳忲勑勖䷻䷺勒動专䷸勓勔䷲䷳偠䷳䷲䷳偡䷳䷲䷳偢䷳且䷸勗勚丒䷷勘務䷲䷳偣䷳䷲䷳偤䷳䷳慤勛勜䷲䷳健䷳䷲䷳偦䷳丕䷸勞勥下均募勠"
u"䷲䷳偧䷳专䷸勡勤世䷸勢勣䷲䷳偨䷳䷲䷳偩䷳䷲䷳偪䷳下墛勦勩丌䮰勧勨䷲䷳偫䷳䷲䷳偬䷳丌䳜勪勫䷲䷳偭䷳䷲䷳偮䷳七䰔勭勮䷲䷳偯䷳䷽乢勯勾䷳梽勰勷䷴䷶勱勴丐掄勲勳䷲䷳偰䷳䷲䷳偱䷳世䷶勵勶䷲䷳偲䷳䷲䷳偳䷳丑䷹勸勻下嫆勹勺䷲䷳側䷳䷲䷳偵䷳下娕勼勽䷲䷳偶䷳䷲䷳偷䷳丁䷳勿匆丕䷹匀匃丌䷚匁匂䷲䷳偸䷳䷲䷳偹䷳丐槇匄包䷲䷳偺䷳䷲䷳偻䷳䷶丁匇匈䷲䷳偼䷳丐栞匉匊䷲䷳偽䷳䷲䷳偾䷳䷴䷳匌升䷶䷳匍匲三䷳匎匡䷸䷶匏匜万埁匐北䷸䷵匑匔䷸䷴匒匓䷲䷳偿䷳䷲䷳傀䷳万厊匕化䷲䷳傁䷳䷲䷳傂䷳与䷳匘匛下圩匙匚䷲䷳傃䷳䷲䷳傄䷳"
u"䷲䷳傅䷳䷺䷹匝匞䷲䷳傆䷳䷼丄匟匠䷲䷳傇䷳䷲䷳傈䷳三俹匢匩万䪴匣匤䷲䷳傉䷳且䷸匥匦䷲䷳傊䷳万佥匧匨䷲䷳傋䷳䷲䷳傌䷳丐戛匪匫䷲䷳傍䷳下尦匬匯专䷸匭匮䷲䷳傎䷳䷲䷳傏䷳䷼䷳匰匱䷲䷳傐䷳䷲䷳傑䷳与婁匳卂三䷳匴匽䷷䷳匵匼䷳悰匶匹万啕匷匸䷲䷳傒䷳䷲䷳傓䷳䷳投区医䷲䷳傔䷳䷲䷳傕䷳䷲䷳傖䷳万䦀匾匿䷲䷳傗䷳䷳悳區十䷲䷳傘䷳䷲䷳備䷳万圹千卄䷲䷳傚䷳丒䷷卅卆䷲䷳傛䷳䷲䷳傜䷳䷾佀午卓䷵䷹卉卐䷵䷵半卋䷲䷳傝䷳专䷸卌协丌偯卍华䷲䷳傞䷳䷲䷳傟䷳䷲䷳傠䷳䷳惕卑卒䷲䷳傡䷳䷲䷳傢䷳丐扐協单䷲䷳傣䷳䷲䷳傤䷳不䷳南呴"
u"䷷䷵単厱丁伹卙厤䷼丄博厉丐岓卛卬䷳嚸卜卟䷳嗇卝卞䷲䷳傥䷳䷲䷳傦䷳䷶䷳占卧䷸䷳卡卤一䶓卢卣䷲䷳傧䷳䷲䷳储䷳䷽䷞卥卦䷲䷳傩䷳䷲䷳傪䷳䷽专卨卫䷾䷳卩卪䷲䷳傫䷳䷲䷳催䷳䷲䷳傭䷳䷾仄卭卼䷽乯卮卵䷽䷛卯卲丈䢓印危䷲䷳傮䷳䷲䷳傯䷳丐惺即却䷲䷳傰䷳䷲䷳傱䷳丐戱卶卹专䷸卷卸䷲䷳傲䷳䷲䷳傳䷳䷽仂卺卻䷲䷳傴䷳䷲䷳債䷳䷸䷳卽厂七䷳卾厁一买卿厀䷲䷳傶䷳䷲䷳傷䷳䷲䷳傸䷳三䰡厃历丐憥厄厅䷲䷳傹䷳䷲䷳傺䷳䷿乓厇厈䷲䷳傻䷳䷲䷳傼䷳丐庡厊厕䷻七压厐䷶䷳厌厏䷹䷵厍厎䷲䷳傽䷳䷲䷳傾䷳䷲䷳傿䷳丄䱷厑厒䷲䷳僀䷳七䨱厓厔"
u"䷲䷳僁䷳䷲䷳僂䷳䷶䷳厖厡䷸䷳厗厞丌傀厘厛丐忿厙厚䷲䷳僃䷳䷲䷳僄䷳丆亁厜厝䷲䷳僅䷳䷲䷳僆䷳丐戳原厠䷲䷳僇䷳䷲䷳僈䷳䷾乮厢厣䷲䷳僉䷳䷲䷳僊䷳䷳娋厥厪䷽伒厦厧䷲䷳僋䷳䷿䲏厨厩䷲䷳僌䷳䷲䷳働䷳䷶丅厫厰七䫘厬厭䷲䷳僎䷳䷵䷸厮厯䷲䷳像䷳䷲䷳僐䷳䷲䷳僑䷳丐尴厲吅䷽乭厳叨䷶䷸厴反䷽䷂厵厾三䰏厶厷䷲䷳僒䷳一丅厸去专䷹厹厺䷲䷳僓䷳䷲䷳僔䷳䷼七厼厽䷲䷳僕䷳䷲䷳僖䷳一䵍县叆专䷸叀參丅挷叁参䷲䷳僗䷳䷲䷳僘䷳䷿䱲叄叅䷲䷳僙䷳䷲䷳僚䷳䷶䷳叇及丅媱又叉䷲䷳僛䷳䷲䷳僜䷳䷻丁友双䷲䷳僝䷳䷲䷳僞䷳䷳壴収叛一䷳叏取"
u"䷼丁叐叓䷽䷳发叒䷲䷳僟䷳䷲䷳僠䷳下厀叔叕䷲䷳僡䷳䷲䷳僢䷳䷵䷹受叚䷳圥变叙䷲䷳僣䷳䷲䷳僤䷳䷲䷳僥䷳䷵䷳叜叡与䷳叝叠䷺䷶叞叟䷲䷳僦䷳䷲䷳僧䷳䷲䷳僨䷳䷵䷸叢句䷶丁口古䷲䷳僩䷳䷲䷳僪䷳䷵䷹另叧䷲䷳僫䷳䷲䷳僬䷳䷵䷵叩司䷶䷳只叱䷳吼叫召䷲䷳僭䷳三䬿叭叮䷲䷳僮䷳䷺䷵可台䷲䷳僯䷳䷲䷳僰䷳丐堈史右䷲䷳僱䷳䷻七叴号下嘯叵叶䷲䷳僲䷳䷲䷳僳䷳䷲䷳僴䷳䷳嫝叹各䷳地叺叿万䔨叻叼䷲䷳僵䷳䷳哂叽叾䷲䷳僶䷳䷲䷳僷䷳万䒎吀吁䷲䷳僸䷳䷽俰吂吃䷲䷳價䷳䷲䷳僺䷳䷲䷳僻䷳䷷䷷吆吽丐戼吇吤䷴䷳合吗䷹䷷吉吐䷿䷙吊名䷿䶥吋同"
u"䷲䷳僼䷳䷲䷳僽䷳丑䷸后吏䷲䷳僾䷳䷲䷳僿䷳䷶䷳向吔七䩏吒吓䷲䷳儀䷳䷲䷳儁䷳䷹䷹吕吖䷲䷳儂䷳䷲䷳儃䷳丁儰吘吟䷻䷼吙吜䷾佪吚君䷲䷳億䷳䷲䷳儅䷳丁亁吝吞䷲䷳儆䷳䷲䷳儇䷳䷵䷹吠吣䷻䷼吡吢䷲䷳儈䷳䷲䷳儉䷳䷲䷳儊䷳䷴䷳吥吴䷼䷼否吭丐掴吧吪䷼䷵吨吩䷲䷳儋䷳䷲䷳儌䷳䷼䷶含听䷲䷳儍䷳䷲䷳儎䷳䷻䷳吮吱䷼丄启吰䷲䷳儏䷳䷲䷳儐䷳䷹䷸吲吳䷲䷳儑䷳䷲䷳儒䷳䷾仙吵吺下幉吶吷䷲䷳儓䷳丁丼吸吹䷲䷳儔䷳䷲䷳儕䷳丌䳤吻吼䷲䷳儖䷳䷲䷳儗䷳䷾乤吾呙专䷸吿呌专䷶呀呇万䥞呁呄三䷳呂呃䷲䷳儘䷳䷲䷳儙䷳丕䷸呅呆䷲䷳儚䷳䷲䷳儛䷳"
u"䷶䷼呈呋世䷹呉告䷲䷳儜䷳䷲䷳儝䷳䷲䷳儞䷳䷼䷶呍呔丕䷸呎呑䷳挶呏呐䷲䷳償䷳䷲䷳儠䷳䷼䷳呒呓䷲䷳儡䷳䷲䷳儢䷳丑䷷呕呖䷲䷳儣䷳下崬呗员䷲䷳儤䷳䷲䷳儥䷳丐抦呚呧䷳幷呛呠世䷸呜呝䷲䷳儦䷳一䷝呞呟䷲䷳儧䷳䷲䷳儨䷳䷸䷴呡呤一䷳呢呣䷲䷳儩䷳䷲䷳優䷳䷳怷呥呦䷲䷳儫䷳䷲䷳儬䷳䷽丑周呭专䷵呩呪䷲䷳儭䷳䷸䷳呫呬䷲䷳儮䷳䷲䷳儯䷳上䷳呮呱万俶呯呰䷲䷳儰䷳䷲䷳儱䷳世䷸呲味䷲䷳儲䷳䷲䷳儳䷳不丑呵哮䷹䷷呶哑与䷳呷咰䷳恒呸咑丐峥呹咄且䷸呺呿一䷝呻呼䷲䷳儴䷳䷳幺命呾䷲䷳儵䷳䷲䷳儶䷳䷸䷳咀咃一三咁咂䷲䷳儷䷳䷲䷳儸䷳"
u"䷲䷳儹䷳䷵䷽咅咊䷼丅咆咉丕䷸咇咈䷲䷳儺䷳䷲䷳儻䷳䷲䷳儼䷳丒䷳咋咎丕䷹和咍䷲䷳儽䷳䷲䷳儾䷳专䷵咏咐䷲䷳儿䷳䷲䷳兀䷳䷿䷃咒咡一丂咓咚不䷻咔咗䷵䷷咕咖䷲䷳允䷳䷲䷳兂䷳且䷹咘咙䷲䷳元䷳䷲䷳兄䷳䷵䷶咛咞不䷵咜咝䷲䷳充䷳䷲䷳兆䷳丐峳咟咠䷲䷳兇䷳䷲䷳先䷳且䷴咢咩丒䷳咣咦丐慧咤咥䷲䷳光䷳䷲䷳兊䷳䷵䷽咧咨䷲䷳克䷳䷲䷳兌䷳专䷵咪咭丐慤咫咬䷲䷳免䷳䷲䷳兎䷳世䷹咮咯䷲䷳兏䷳䷲䷳児䷳䷶䷳咱哆丐愗咲咽䷿与咳咸䷳恭咴咷丒䷸咵咶䷲䷳兑䷳䷲䷳兒䷳䷲䷳兓䷳丅徊咹咺䷲䷳兔䷳丏搖咻咼䷲䷳兕䷳䷲䷳兖䷳一也咾哃丏巛咿哀"
u"䷲䷳兗䷳专䷶品哂䷲䷳兘䷳䷲䷳兙䷳三䨵哄哅䷲䷳党䷳䷲䷳兛䷳丄䷳哇哐上倧哈哏三䩥哉哌丏椱哊哋䷲䷳兜䷳䷲䷳兝䷳下岄响哎䷲䷳兞䷳䷲䷳兟䷳䷲䷳兠䷳䷲䷳兡䷳七䩸哒哟䷼丅哓哚丑䷹哔哕䷲䷳兢䷳丒䷸哖哙䷺䷶哗哘䷲䷳兣䷳䷲䷳兤䷳䷲䷳入䷳丐徯哛哜䷲䷳兦䷳专䷸哝哞䷲䷳內䷳䷲䷳全䷳且䷶哠哥䷿今員哤不䷶哢哣䷲䷳兩䷳䷲䷳兪䷳䷲䷳八䷳不䷼哦哭丄䷇哧哨䷲䷳公䷳䷶䷳哩哬䷼丄哪哫䷲䷳六䷳䷲䷳兮䷳䷲䷳兯䷳䷲䷳兰䷳䷼䷻哯啐丐徲哰唗丐岙哱唀丁仜哲哿丒䷵哳哸䷳嬛哴哵䷲䷳共䷳䷿䴃哶哷䷲䷳兲䷳䷲䷳关䷳䷸䷳哹哼一䷍哺哻䷲䷳兴䷳"
u"䷲䷳兵䷳䷶䷳哽哾䷲䷳其䷳䷲䷳具䷳䷲䷳典䷳专䷹唁唌专䷶唂唉䷿䶄唃唆䷾亪唄唅䷲䷳兹䷳䷲䷳兺䷳一䶴唇唈䷲䷳养䷳䷲䷳兼䷳䷶䷵唊唋䷲䷳兽䷳䷲䷳兾䷳一䷺唍唒䷾丯唎唏䷲䷳兿䷳䷸䷴唐唑䷲䷳冀䷳䷲䷳冁䷳䷶䷳唓唖丆䩿唔唕䷲䷳冂䷳䷲䷳冃䷳䷲䷳冄䷳䷾亚唘唷专䷹唙唨专䷶唚唡䷾丶唛唞专䷵唜唝䷲䷳内䷳䷲䷳円䷳丐捈唟唠䷲䷳冇䷳䷲䷳冈䷳䷶䷳唢唥丑䷸唣唤䷲䷳冉䷳䷲䷳冊䷳丁侔唦唧䷲䷳冋䷳䷲䷳册䷳䷾丯唩唰丏懘唪唭䷽䷞唫唬䷲䷳再䷳䷲䷳冎䷳且䷸售唯䷲䷳冏䷳䷲䷳冐䷳䷽䷦唱唴䷳惉唲唳䷲䷳冑䷳䷲䷳冒䷳丐撿唵唶䷲䷳冓䷳䷲䷳冔䷳"
u"䷽䷯唸啃专䷸唹唾专䷶唺唽丐捽唻唼䷲䷳冕䷳䷲䷳冖䷳䷲䷳冗䷳万䷳唿啂一乁啀啁䷲䷳冘䷳䷲䷳写䷳䷲䷳冚䷳䷸䷳啄啋不嗵啅啈一䷌商啇䷲䷳军䷳䷲䷳农䷳世䷶啉啊䷲䷳冝䷳䷲䷳冞䷳䷿业啌啍䷲䷳冟䷳丌侓啎問䷲䷳冠䷳䷲䷳冡䷳䷶䷳啑啰专䷹啒啡专䷶啓啞䷼丄啔啙丈䷳啕啘丐孔啖啗䷲䷳冢䷳䷲䷳冣䷳䷲䷳冤䷳丐广啚啛䷲䷳冥䷳䷼丅啜啝䷲䷳冦䷳䷲䷳冧䷳丑䷸啟啠䷲䷳冨䷳䷲䷳冩䷳䷼丅啢啭丐徃啣啨䷻䷳啤啥䷲䷳冪䷳䷽䷺啦啧䷲䷳冫䷳䷲䷳冬䷳七䩔啩啪䷲䷳冭䷳䷽䷡啫啬䷲䷳冮䷳䷲䷳冯䷳䷸䷳啮啯䷲䷳冰䷳䷲䷳冱䷳七䲅啱啴䷻丂啲啳䷲䷳冲䷳"
u"䷲䷳决䷳䷳姼啵啶䷲䷳冴䷳䷾中啷啺专䷹啸啹䷲䷳况䷳䷲䷳冶䷳䷽丩啻啾丌亨啼啽䷲䷳冷䷳䷲䷳冸䷳丕䷸啿喀䷲䷳冹䷳䷲䷳冺䷳䷷䷳喂圭丐惎喃噖丐帰善嗱䷴䷳喅嗜丐崭喆喱䷼䷹喇喠丐峇喈喗䷾䷳喉喐丐妫喊喍䷳女喋喌䷲䷳冻䷳䷲䷳冼䷳且䷹喎喏䷲䷳冽䷳䷲䷳冾䷳䷿䴟喑喔一䷶喒喓䷲䷳冿䷳䷲䷳净䷳䷿䵌喕喖䷲䷳凁䷳䷲䷳凂䷳䷽䶈喘喙䷲䷳凃䷳且䷹喚喝丐崋喛喜䷲䷳凄䷳䷲䷳凅䷳丒䷷喞喟䷲䷳准䷳䷲䷳凇䷳七䰆喡喨万䙢喢喣䷲䷳凈䷳䷶䷼喤喧䷽丵喥喦䷲䷳凉䷳䷲䷳凊䷳䷲䷳凋䷳丐售喩喪䷲䷳凌䷳䷸䷵喫單与勮喬喭䷲䷳凍䷳䷲䷳凎䷳䷶䷳喯喰"
u"䷲䷳减䷳䷲䷳凐䷳䷳憧喲嗇下审喳嗀䷿䶬喴喻丒䷸喵喸丌僖営喷䷲䷳凑䷳䷲䷳凒䷳世䷸喹喺䷲䷳凓䷳䷲䷳凔䷳丑䷹喼喽䷲䷳凕䷳䷹䷳喾喿䷲䷳凖䷳䷲䷳凗䷳䷶䷳嗁嗆一䶤嗂嗃䷲䷳凘䷳下徟嗄嗅䷲䷳凙䷳䷲䷳凚䷳䷲䷳凛䷳丐巄嗈嗓䷽䶮嗉嗌䷽䵨嗊嗋䷲䷳凜䷳䷲䷳凝䷳丑䷸嗍嗐丐嶒嗎嗏䷲䷳凞䷳䷲䷳凟䷳专䷴嗑嗒䷲䷳几䷳䷲䷳凡䷳䷽䷖嗔嗙丌僋嗕嗘世䷶嗖嗗䷲䷳凢䷳䷲䷳凣䷳䷲䷳凤䷳䷽丈嗚嗛䷲䷳凥䷳䷲䷳処䷳䷳孥嗝嗨䷶丁嗞嗟䷲䷳凧䷳䷳塉嗠嗥䷽亊嗡嗢䷲䷳凨䷳䷳嗲嗣嗤䷲䷳凩䷳䷲䷳凪䷳䷽伒嗦嗧䷲䷳凫䷳䷲䷳凬䷳万䷳嗩嗰䷾伂嗪嗭䷵䷵嗫嗬"
u"䷲䷳凭䷳䷲䷳凮䷳丌併嗮嗯䷲䷳凯䷳䷲䷳凰䷳䷲䷳凱䷳䷼䷳嗲嘵䷳懙嗳嘖一䶂嗴嘁丐廹嗵嗺丌䴤嗶嗷䷲䷳凲䷳䷿䶢嗸嗹䷲䷳凳䷳䷲䷳凴䷳丒䷵嗻嗼䷲䷳凵䷳䷶䷸嗽嘀丌佑嗾嗿䷲䷳凶䷳䷲䷳凷䷳䷲䷳凸䷳一乘嘂嘍丑䷹嘃嘈下惆嘄嘇世䷸嘅嘆䷲䷳凹䷳䷲䷳出䷳䷲䷳击䷳丐弄嘉嘊䷲䷳凼䷳下嫲嘋嘌䷲䷳函䷳䷲䷳凾䷳䷸䷳嘎嘕丐忤嘏嘒丑䷸嘐嘑䷲䷳凿䷳䷲䷳刀䷳且䷸嘓嘔䷲䷳刁䷳䷲䷳刂䷳䷲䷳刃䷳䷸䷳嘗嘴丑䷶嘘嘥丌仯嘙嘠丒䷸嘚嘝丑䷵嘛嘜䷲䷳刄䷳䷲䷳刅䷳世䷹嘞嘟䷲䷳分䷳䷲䷳切䷳䷾乯嘡嘢䷲䷳刈䷳丌倝嘣嘤䷲䷳刉䷳䷲䷳刊䷳丐張嘦嘭䷳拄嘧嘪"
u"䷽䷐嘨嘩䷲䷳刋䷳䷲䷳刌䷳下娢嘫嘬䷲䷳刍䷳䷲䷳刎䷳䷽䶽嘮嘱䷾亜嘯嘰䷲䷳刏䷳䷲䷳刐䷳专䷴嘲嘳䷲䷳刑䷳䷲䷳划䷳䷲䷳刓䷳䷴䷳嘶噑䷿乚嘷噊七䩵嘸嘻䷺䷴嘹嘺䷲䷳刔䷳䷲䷳刕䷳䷸䷳嘼噃䷻䷳嘽噀䷳怸嘾嘿䷲䷳刖䷳䷲䷳列䷳䷿䶴噁噂䷲䷳刘䷳䷲䷳则䷳䷶䷳噄噇䷸䷶噅噆䷲䷳刚䷳䷲䷳创䷳䷾䷳噈噉䷲䷳刜䷳䷲䷳初䷳与䷳噋噐且䷸噌噏一䷲噍噎䷲䷳刞䷳䷲䷳刟䷳䷲䷳删䷳䷲䷳刡䷳䷳崝噒噓䷲䷳刢䷳䷾乞噔噕䷲䷳刣䷳䷲䷳判䷳䷸䷳噗囮下唃噘嚕䷹䷳噙嚔䷾仏噚噹䷾䷳噛噪一䶰噜噣丌匇噝噠丑䷶噞噟䷲䷳別䷳䷲䷳刦䷳䷽䷳噡噢䷲䷳刧䷳䷲䷳刨䷳"
u"世䷵噤噧䷿乖噥噦䷲䷳利䷳䷲䷳刪䷳丒䷹器噩䷲䷳别䷳䷲䷳刬䷳丌亂噫噲䷳昢噬噯䷽丹噭噮䷲䷳刭䷳䷲䷳刮䷳一䶗噰噱䷲䷳刯䷳䷲䷳到䷳䷽两噳噶丌俠噴噵䷲䷳刱䷳䷲䷳刲䷳䷾亭噷噸䷲䷳刳䷳䷲䷳刴䷳一乧噺嚉丌䤼噻嚂丌䛸噼噿丕䷶噽噾䷲䷳刵䷳䷲䷳制䷳一䶇嚀嚁䷲䷳刷䷳䷲䷳券䷳丑䷸嚃嚆丌债嚄嚅䷲䷳刹䷳䷲䷳刺䷳世䷸嚇嚈䷲䷳刻䷳䷲䷳刼䷳䷴䷳嚊嚑丐攮嚋嚎丑䷶嚌嚍䷲䷳刽䷳䷲䷳刾䷳丕䷵嚏嚐䷲䷳刿䷳䷲䷳剀䷳世䷸嚒嚓䷲䷳剁䷳䷲䷳剂䷳䷲䷳剃䷳䷶䷷嚖囑丐棓嚗嚴䷾䷳嚘嚥丒䷸嚙嚠一䶟嚚嚝且䷸嚛嚜䷲䷳剄䷳䷲䷳剅䷳一丫嚞嚟䷲䷳剆䷳"
u"䷲䷳則䷳䷳暕嚡嚤一亿嚢嚣䷲䷳剈䷳䷲䷳剉䷳䷲䷳削䷳䷻䷳嚦嚭且䷸嚧嚪丌偍嚨嚩䷲䷳剋䷳䷲䷳剌䷳专䷵嚫嚬䷲䷳前䷳䷲䷳剎䷳丐挈嚮嚱一乎嚯嚰䷲䷳剏䷳䷲䷳剐䷳䷻䷹嚲嚳䷲䷳剑䷳䷲䷳剒䷳丕䷸嚵囂䷶䷳嚶嚽䷳棪嚷嚺专䷷嚸嚹䷲䷳剓䷳䷲䷳剔䷳下圷嚻嚼䷲䷳剕䷳䷲䷳剖䷳䷿䷸嚾囁丒䷹嚿囀䷲䷳剗䷳䷲䷳剘䷳䷲䷳剙䷳䷶䷴囃囊世䷸囄囇世䷶囅囆䷲䷳剚䷳䷲䷳剛䷳且䷹囈囉䷲䷳剜䷳䷲䷳剝䷳䷳沢囋囎丐櫩囌囍䷲䷳剞䷳䷲䷳剟䷳丌亽囏囐䷲䷳剠䷳䷲䷳剡䷳䷹䷳囒园䷽乪囓因丐摛囔囙䷶䷾囕囖䷲䷳剢䷳䷶一囗囘䷲䷳剣䷳䷲䷳剤䷳丑䷹囚囝世䷷四囜"
u"䷲䷳剥䷳䷲䷳剦䷳䷶丅回囟䷲䷳剧䷳䷲䷳剨䷳䷵䷳囡囨丌乵团囥丐湏団囤䷲䷳剩䷳䷲䷳剪䷳丐炻囦囧䷲䷳剫䷳䷲䷳剬䷳䷶丁囩囪䷲䷳剭䷳丐桋囫囬䷲䷳剮䷳䷲䷳副䷳䷲䷳剰䷳䷴䷳囯圠三乁困國䷶䷳囱圂䷸䷶囲国万喝図囸䷽䷄围囵䷲䷳剱䷳丑䷸囶囷䷲䷳割䷳䷲䷳剳䷳与䷳囹囼下妋固囻䷲䷳剴䷳䷲䷳創䷳䷲䷳剶䷳䷺䷹图囿䷲䷳剷䷳䷼丄圀圁䷲䷳剸䷳䷲䷳剹䷳与屧圃圈万垟圄圇䷳忤圅圆䷲䷳剺䷳䷲䷳剻䷳䷲䷳剼䷳七䰄圉圊䷲䷳剽䷳䷲䷳剾䷳万䲱圌圏万䛶圍圎䷲䷳剿䷳䷲䷳劀䷳下嫶圐圗䷶䷶圑圖丐撱園圓䷲䷳劁䷳䷾仚圔圕䷲䷳劂䷳䷲䷳劃䷳䷲䷳劄䷳"
u"䷶䷳團土专䷸圙圜丕䷹圚圛䷲䷳劅䷳䷲䷳劆䷳下悗圝圞䷲䷳劇䷳䷲䷳劈䷳䷲䷳劉䷳䷾伉圡圪䷸䷵圢圣䷲䷳劊䷳与䷸圤圩䷽佟圥在䷵䷹圦圧䷲䷳劋䷳䷲䷳劌䷳䷲䷳劍䷳䷲䷳劎䷳丐掐圫圬䷲䷳劏䷳䷲䷳劐䷳不䷳圮塝丐惿圯埒丁䷳地垣丐彲圱坮䷽䷜圲坑䷼七圳坂䷾井圴圻丐备圵圸䷳婌圶圷䷲䷳劑䷳䷲䷳劒䷳与䷳圹场䷲䷳劓䷳䷲䷳劔䷳䷶䷳圼圿一䶭圽圾䷲䷳劕䷳䷲䷳劖䷳丐噴址坁䷲䷳劗䷳䷲䷳劘䷳䷶䷳坃坊䷿䷳坄均䷻丄坅坆䷲䷳劙䷳䷲䷳劚䷳丏帟坈坉䷲䷳力䷳䷲䷳劜䷳䷻丄坋坎䷶䷻坌坍䷲䷳劝䷳䷲䷳办䷳丐嬠坏坐䷲䷳功䷳䷲䷳加䷳䷶䷳坒坡三䲇坓坚"
u"丏拥坔块七䰀坕坖䷲䷳务䷳䷲䷳劢䷳䷻䷶坘坙䷲䷳劣䷳䷲䷳劤䷳䷿䶛坛坞一䶬坜坝䷲䷳劥䷳䷲䷳劦䷳䷻䷹坟坠䷲䷳劧䷳䷲䷳动䷳䷳圙坢坧䷿亷坣坦丁䷖坤坥䷲䷳助䷳䷲䷳努䷳䷲䷳劫䷳䷻丄坨坫与勮坩坪䷲䷳劬䷳䷲䷳劭䷳七䪺坬坭䷲䷳劮䷳䷲䷳劯䷳䷹䷹坯垌䷿䷁坰坿丅曘坱坸䷷䷵坲坵䷾仃坳坴䷲䷳劰䷳䷲䷳励䷳䷷䷶坶坷䷲䷳劲䷳䷲䷳劳䷳䷾产坹坼丅槞坺坻䷲䷳労䷳䷲䷳劵䷳䷷䷵坽坾䷲䷳劶䷳䷲䷳劷䷳䷷䷵垀垅三䰀垁垂䷲䷳劸䷳䷳嶙垃垄䷲䷳効䷳䷲䷳劺䷳䷼丄垆垉䷹䷵垇垈䷲䷳劻䷳䷲䷳劼䷳丅峃垊型䷲䷳劽䷳䷲䷳劾䷳七䭬垍垚丄䷩垎垕丌䰗垏垒"
u"七䨢垐垑䷲䷳势䷳䷲䷳勀䷳丕䷸垓垔䷲䷳勁䷳䷲䷳勂䷳丄位垖垙丅抎垗垘䷲䷳勃䷳䷲䷳勄䷳䷲䷳勅䷳䷷䷵垛垞䷽䷒垜垝䷲䷳勆䷳䷲䷳勇䷳䷸䷳垟垢䷳彆垠垡䷲䷳勈䷳䷲䷳勉䷳䷲䷳勊䷳䷽亮垤垻䷵䷹垥垺䷻䷳垦垯丁僵垧垮䷵䷷垨垫䷶丁垩垪䷲䷳勋䷳䷲䷳勌䷳丂䷉垬垭䷲䷳勍䷳䷲䷳勎䷳䷲䷳勏䷳䷼丄垰垷䷳妎垱垴䷳垻垲垳䷲䷳勐䷳䷲䷳勑䷳䷻䷼垵垶䷲䷳勒䷳䷲䷳勓䷳丄䲱垸垹䷲䷳勔䷳䷲䷳動䷳䷲䷳勖䷳䷳媖垼埉䷳喬垽埂万䡧垾垿䷲䷳勗䷳世䷸埀埁䷲䷳勘䷳䷲䷳務䷳丐嵖埃埈䷿䱼埄埅䷲䷳勚䷳下唃埆埇䷲䷳勛䷳䷲䷳勜䷳䷲䷳勝䷳䷻䷻埊埑丁偬埋埐"
u"专䷵埌埍䷲䷳勞䷳一井城埏䷲䷳募䷳䷲䷳勠䷳䷲䷳勡䷳䷲䷳勢䷳䷷䷵埓堔七䰄埔埡七䩗埕埞䷺䷷埖埗䷲䷳勣䷳丆䥕埘埙䷲䷳勤䷳䷳慧埚埛䷲䷳勥䷳丌侊埜埝䷲䷳勦䷳䷲䷳勧䷳丄予域埠䷲䷳勨䷳䷲䷳勩䷳䷾亭埢培䷸䷳埣埮丕䷹埤埩丑䷷埥埦䷲䷳勪䷳䷳憦埧埨䷲䷳勫䷳䷲䷳勬䷳䷽䷰埪埭世䷸埫埬䷲䷳勭䷳䷲䷳勮䷳䷲䷳勯䷳䷿乑埯埴䷽䷳埰埳一乭埱埲䷲䷳勰䷳䷲䷳勱䷳䷲䷳勲䷳䷽䶬埵埶䷲䷳勳䷳下娳執埸䷲䷳勴䷳䷲䷳勵䷳䷸䷳基堉䷽䶦埻堂丌䵗埼埿丆䡼埽埾䷲䷳勶䷳䷲䷳勷䷳䷾亽堀堁䷲䷳勸䷳䷲䷳勹䷳世䷸堃堆一䷇堄堅䷲䷳勺䷳䷲䷳勻䷳䷹䷶堇堈"
u"䷲䷳勼䷳䷲䷳勽䷳䷿久堊堏䷼䷶堋堌䷲䷳勾䷳专䷸堍堎䷲䷳勿䷳䷲䷳匀䷳丏文堐堓丆偩堑堒䷲䷳匁䷳䷲䷳匂䷳䷲䷳匃䷳䷷䷶堕塂䷴䷶堖堵䷼七堗堦䷿䷳堘堟丑䷸堙堜世䷹堚堛䷲䷳匄䷳䷲䷳包䷳专䷵堝堞䷲䷳匆䷳䷲䷳匇䷳丐捝堠堣丏弝堡堢䷲䷳匈䷳䷲䷳匉䷳䷼䷴堤堥䷲䷳匊䷳䷲䷳匋䷳䷻䷿堧堮䷾买堨堫䷺䷶堩堪䷲䷳匌䷳䷲䷳匍䷳䷺䷸堬堭䷲䷳匎䷳䷲䷳匏䷳䷻丄堯堲䷼丄堰報䷲䷳匐䷳䷲䷳匑䷳七䨮堳場䷲䷳匒䷳䷲䷳匓䷳䷾佛堶堽丁冖堷堼下娔堸堹䷲䷳匔䷳䷵䷵堺堻䷲䷳匕䷳䷲䷳化䷳䷲䷳北䷳一䵷堾堿䷲䷳匘䷳丑䷸塀塁䷲䷳匙䷳䷲䷳匚䷳䷾䷶塃塎"
u"䷸䷵塄塍万䈳塅塆䷲䷳匛䷳丕䷹塇塊丑䷹塈塉䷲䷳匜䷳䷲䷳匝䷳三䰊塋塌䷲䷳匞䷳䷲䷳匟䷳䷲䷳匠䷳三䰓塏塐䷲䷳匡䷳丕䷸塑塖䷾乼塒塓䷲䷳匢䷳䷸䷵塔塕䷲䷳匣䷳䷲䷳匤䷳䷸䷴塗塚丆匀塘塙䷲䷳匥䷳䷲䷳匦䷳丐敷塛塜䷲䷳匧䷳䷲䷳匨䷳䷴䷷塞壗䷼䷻塟墬丐嵜塠塻丒䷵塡塪䷳壋塢塣䷲䷳匩䷳䷿䴐塤塥䷲䷳匪䷳䷸䷳塦塩丅慡塧塨䷲䷳匫䷳䷲䷳匬䷳䷲䷳匭䷳世䷸填塲世䷶塬塱䷸䷴塭塰丒䷸塮塯䷲䷳匮䷳䷲䷳匯䷳䷲䷳匰䷳䷲䷳匱䷳丐夠塳塴䷲䷳匲䷳一丙塵塸一䶝塶塷䷲䷳匳䷳䷲䷳匴䷳丌䰅塹塺䷲䷳匵䷳䷲䷳匶䷳䷾丩塼墍丏壵塽墀丑䷹塾塿䷲䷳匷䷳"
u"䷲䷳匸䷳丑䷸墁墆丑䷶墂墅丌僱境墄䷲䷳匹䷳䷲䷳区䷳䷲䷳医䷳䷽䷱墇墊丒䷸墈墉䷲䷳匼䷳䷲䷳匽䷳䷿丈墋墌䷲䷳匾䷳䷲䷳匿䷳专䷸墎墝专䷶墏墖丐戣墐墓䷸䷳墑墒䷲䷳區䷳䷲䷳十䷳䷽䷷墔墕䷲䷳卂䷳䷲䷳千䷳丑䷹増墚䷶䷳墘墙䷲䷳卄䷳䷲䷳卅䷳䷽䶴墛墜䷲䷳卆䷳䷲䷳升䷳䷽䷓增墥䷸䷳墟墢䷾仂墠墡䷲䷳午䷳䷲䷳卉䷳世䷸墣墤䷲䷳半䷳䷲䷳卋䷳一习墦墩丐抉墧墨䷲䷳卌䷳䷲䷳卍䷳䷿䷣墪墫䷲䷳华䷳䷲䷳协䷳䷶䷳墭壊专䷸墮墿䷸䷳墯墶䷻丅墰墵䷳御墱墴七䯋墲墳䷲䷳卐䷳䷲䷳卑䷳䷲䷳卒䷳䷲䷳卓䷳专䷶墷墼丐扆墸墻丒䷸墹墺䷲䷳協䷳䷲䷳单䷳"
u"䷲䷳卖䷳丑䷸墽墾䷲䷳南䷳䷲䷳単䷳七䩆壀壃䷳怜壁壂䷲䷳卙䷳䷲䷳博䷳丐屓壄壅䷲䷳卛䷳与䷸壆壉䷼丅壇壈䷲䷳卜䷳䷲䷳卝䷳䷲䷳卞䷳䷻丄壋壖丐定壌壍䷲䷳卟䷳䷽䷦壎壑专䷸壏壐䷲䷳占䷳䷲䷳卡䷳䷾丱壒壓䷲䷳卢䷳䷽乆壔壕䷲䷳卣䷳䷲䷳卤䷳䷲䷳卥䷳䷳忈壘夃䷽䷽壙夀三䪅壚壯䷶䷳壛壦䷿丣壜壡丒䷹壝壠与坓壞壟䷲䷳卦䷳䷲䷳卧䷳䷲䷳卨䷳丏怉壢壣䷲䷳卩䷳丕䷸壤壥䷲䷳卪䷳䷲䷳卫䷳䷻䷼壧壮万傎壨士不䷻壩壪䷲䷳卬䷳䷲䷳卭䷳丑䷹壬壭䷲䷳卮䷳䷲䷳卯䷳䷲䷳印䷳䷼丄声壹专䷵壱壴不䷼売壳䷲䷳危䷳䷲䷳卲䷳丐圃壵壶䷲䷳即䷳专䷸壷壸"
u"䷲䷳却䷳䷲䷳卵䷳䷻丄壺壿䷳尰壻壼䷲䷳卶䷳䷻䷺壽壾䷲䷳卷䷳䷲䷳卸䷳䷲䷳卹䷳䷳嬊夁夂䷲䷳卺䷳䷲䷳卻䷳与䷳处天䷹䷷夅夠丒䷳夆夓䷵䷽备夎且䷷夈夋专䷴変夊䷲䷳卼䷳䷲䷳卽䷳丏戁夌复䷲䷳卾䷳䷲䷳卿䷳䷳愧夏夒专䷸夐夑䷲䷳厀䷳䷲䷳厁䷳䷲䷳厂䷳䷿䷮夔夛丐库夕夘不䷼外夗䷲䷳厃䷳䷲䷳厄䷳不䷹夙多䷲䷳厅䷳䷲䷳历䷳丂䷳夜够专䷵夝夞䷲䷳厇䷳䷲䷳厈䷳䷲䷳厉䷳䷵䷻夡夨丈倝夢大丄伅夣夦不䷷夤夥䷲䷳厊䷳䷲䷳压䷳䷲䷳厌䷳䷲䷳厍䷳䷲䷳厎䷳丒䷵太夳下彼夫央丏恣夬夭䷲䷳厏䷳䷲䷳厐䷳丕䷸夯夰䷲䷳厑䷳万啔失夲䷲䷳厒䷳䷲䷳厓䷳"
u"䷶䷳头夻䷳恈夵夶䷲䷳厔䷳䷼七夷夺专䷸夸夹䷲䷳厕䷳䷲䷳厖䷳䷲䷳厗䷳䷺䷵夼奁三䨑夽夾䷲䷳厘䷳䷻䷴夿奀䷲䷳厙䷳䷲䷳厚䷳䷲䷳厛䷳";
	inline static short policyLeaf[1449][9] = {};
	inline static constexpr char16_t policyLeafData[] =
u"䘵䖡䚧䓫䓠䓮䕀䡹䙧䖁䠑䓶䓠䓠䏨䙤䓠䓠䖉䟑䓶䔘䓠䕁䕫䡤䏡䛂䚍䔹䓠䓠䏕䗒䓠䓠䚅䙐䖳䓠䓠䑾䖐䓠䓠䖏䠒䓤䓤䓠䎦䔓䚠䡞䚹䛯䓠䓠䓠䑰䓁䓠䓠䝃䙜䓥䓥䓠䏭䚰䜘䠗䗢䟃䓣䓠䓠䏵䙚䓠䓠䓠䣂䓦䓠䓠䇙䎋䓠䓠䖱䟷䓠䓠䓠䌇䓤䓠䓠䕌䡜䓠䓠䓠䊇䘿䓠䓠䘔䞔䓠䓠䓠䎊䚞䓠䓠䛀䚬䔜䓠䓠䏟䒤䓠䓠䘞䞃䓤䓤䓠䑿䕻䢃䙎䔽䟛䓠䕰䓠䗷䔀䢇䐭䘦䝬䓶䓠䓠䕦䘯䓠䓠䘑䛌䖉䔂䓠䕧䔈䡈䎲䓠䠳䓠䕵䓠䜌䗭䡌䕡䘻䝭䓠䓠䓠䖝䗑䓠䓠䙗䜲䓵䓪䓠䖓䜼䣈䓢䜸䘴䓠䔜䓠䖔䚅䝶䗯䛹䚩䓦䓠䓠䐀䓖䓠䓠䝒䙖䓠䓠䓠䏡䙳䓠䓠䟓䗋䓢䓨䓠䓎䘀䠚䕴䡑䕑䓠䓦䓠䑦䘤䢋䘷䜀䘄䕲䓲䓠䖳"
u"䔩䣈䓔䞥䔠䖺䓩䓠䒖䛁䠿䛙䢢䓭䓠䓸䓠䔶䙿䚋䙕䡕䕍䓠䓦䓠䑨䘃䟔䛁䟊䗞䓠䓠䓠䔇䕟䓠䓠䛧䚣䓠䓾䓠䔗䖜䠖䌅䠟䕲䓨䓯䓠䕐䙔䟹䜸䗭䛍䖓䔜䓠䚥䕳䣈䓨䡆䕢䓠䓠䓠䒎䘪䓠䓠䢩䓸䓠䓧䓠䔇䘮䜫䟏䢥䓰䓠䓴䓠䔪䚁䛣䠨䣂䓦䓠䓠䓠䕝䛦䓠䓠䣂䓢䓠䓤䓠䔷䚒䘾䡻䢝䔊䓠䓡䓠䒲䛊䞈䞽䣇䓠䓠䓡䓠䕓䕑䡧䌳䣄䓢䓠䓢䓠䕨䝑䚚䡄䟨䖴䓠䓬䓠䓤䙮䝃䟸䡾䓻䓠䔏䓠䓙䛀䛬䠣䜽䔣䘟䓨䓠䔣䘀䛬䠴䢝䓿䓠䓬䓠䖆䛿䛇䡊䞉䗺䓠䔅䓠䘫䙠䞷䖌䗐䙈䓠䙰䓠䝪䓡䠗䔫䡀䕀䓰䓸䓠䖠䘼䝹䞠䠻䕙䓠䓳䓠䕙䖽䝤䙛䢭䓮䓠䓮䓠䘢䘼䞇䗮䘑䞗䓠䓠䓠䞂䕈䓠䓠䝨䙀䓠䓠䓠䝋䖡䓠䓠䡤䕄䓠"
u"䓠䓠䔡䗭䓠䓠䡘䔤䔌䓠䓠䔋䗉䓠䓠䛔䔆䚐䓾䓠䔩䕾䠎䚩䗻䗴䙒䔧䓠䘿䔂䠣䕏䠀䖡䓠䓧䓠䙣䕆䣈䓠䗡䛙䓪䗅䓠䠳䖅䡭䕓䣅䓠䓣䓠䓠䓶䓔䓠䓠䝬䓠䘼䓠䓠䔞䔴䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䕑䔥䓠䓠䢻䓠䓭䓠䓠䕁䔷䓠䓠䢓䓠䔕䓠䓠䐲䘛䓠䓠䣈䓠䓠䓠䓠䒌䞃䓠䓠䢾䓠䓪䓠䓠䐟䓐䓠䓠䣈䓠䓠䓠䓠䘐䜧䓠䓠䣈䓠䓠䓠䓠䛙䙣䓠䓠䣈䓠䓠䓠䓠䓝䖛䓠䓠䜡䓠䚇䓠䓠䖔䓿䓠䓠䗌䓠䟜䓠䓠䔒䓬䓠䓠䞥䓠䘃䓠䓠䓫䓥䓠䓠䢼䓠䓬䓠䓠䔋䗘䓠䓠䖰䟸䓠䓠䓠䌅䕍䓠䓠䖥䠃䓠䓠䓠䏐䗞䓠䓠䝪䘾䓠䓠䓠䑒䔛䓠䓠䗅䟣䓠䓠䓠䐥䝦䓠䓠䘷䝱䓠䓠䓠䍶䐂䓠䓠䜧䚁䓠䓠䓠䌈䕱䓠䓠"
u"䛙䛏䓠䓠䓠䋻䞂䓠䓠䟛䗍䓠䓠䓠䎟䘡䓠䓠䚤䜄䓠䓠䓠䎚䘯䓠䓠䞋䘕䓨䓠䓠䎇䙆䓠䓠䜌䘭䓠䕏䓠䕙䒥䢅䗟䡱䔰䓠䓧䓠䌑䕪䔏䣇䣈䓠䓠䓠䓠䎹䝿䓠䓠䣆䓢䓠䓠䓠䊱䘏䓠䓠䢨䓹䓠䓦䓠䎇䖇䛤䠹䡙䕏䓠䓠䓠䎍䕮䓠䓠䢊䔟䓠䓠䓠䒃䓌䓠䓠䢺䓪䓠䓣䓠䐌䗥䢼䑄䡐䕑䓠䓧䓠䍋䚩䠯䛳䟄䗤䓠䓠䓠䎺䝭䓠䓠䢼䓬䓠䓠䓠䏖䜥䓠䓠䝬䘭䓠䓮䓠䏴䒺䢯䒦䡑䕑䓠䓥䓠䏔䗢䓿䣈䟇䗡䓠䓠䓠䑲䜍䓠䓠䛣䚿䓦䓠䓠䏆䕅䓠䓠䠠䖈䓠䓠䓠䐡䘯䓠䓠䢤䔄䓠䓠䓠䏤䖲䓠䓠䣀䓨䓠䓠䓠䎜䒪䓠䓠䢥䓹䓠䓪䓠䐜䖼䝆䟤䢻䓭䓠䓠䓠䌗䙬䓠䓠䣈䓠䓠䓠䓠䐊䟞䓠䓠䢦䔂䓠䓠䓠䐸䖠䓠䓠䣆䓢䓠䓠䓠䑸"
u"䚻䓠䓠䢛䔈䓠䓥䓠䐏䘊䑴䣂䡔䕒䓠䓢䓠䓇䜔䝎䟯䢾䓪䓠䓠䓠䒲䖵䓠䓠䢠䔈䓠䓠䓠䓎䚜䓠䓠䢂䔗䓠䓮䓠䖗䘵䜰䘫䢼䓬䓠䓠䓠䓄䜯䓠䓠䢵䓱䓠䓢䓠䔼䘤䛞䠼䣀䓡䓠䓧䓠䕅䞀䝆䛥䣈䓠䓠䓠䓠䍧䕱䓠䓠䢫䓽䓠䓠䓠䐚䑐䓠䓠䣇䓡䓠䓠䓠䑢䖰䓠䓠䣈䓠䓠䓠䓠䒖䜡䓠䓠䣈䓠䓠䓠䓠䑁䜄䓠䓠䣄䓢䓠䓢䓠䒢䖡䞄䟂䢾䓪䓠䓠䓠䎕䟑䓠䓠䣈䓠䓠䓠䓠䑯䠾䓠䓠䢨䔀䓠䓠䓠䍩䛦䓠䓠䢿䓣䓠䓥䓠䐺䗤䞩䞏䢳䓤䓠䓲䓠䐓䗱䜲䝊䡹䓬䓠䔣䓠䔌䘯䞚䝠䣈䓠䓠䓠䓠䒱䗦䓠䓠䣂䓢䓠䓤䓠䓚䑤䞋䒘䢿䓩䓠䓠䓠䐀䔯䓠䓠䣂䓣䓠䓢䓠䓊䜩䝚䒠䢖䓥䓥䔉䓠䕤䓠䞓䍟䢫䓽䓠䓠䓠䓧䘊䓠䓠䢽䓤䓤"
u"䓤䓠䓊䘪䞙䞭䡩䔮䓠䓱䓠䗁䖐䚯䈯䝬䕴䔋䕽䓠䜉䓳䡈䔁䠠䔼䔖䓶䓠䔓䘨䢬䕅䝭䔯䗡䓪䓠䖯䔙䣄䔹䣀䓠䓨䓠䓠䖠䖆䓠䓠䣈䓠䓠䓠䓠䑭䝬䓠䓠䣈䓠䓠䓠䓠䗥䝉䓠䓠䣈䓠䓠䓠䓠䕰䡚䓠䓠䣈䓠䓠䓠䓠䔼䒯䓠䓠䣈䓠䓠䓠䓠䕺䚱䓠䓠䣈䓠䓠䓠䓠䔒䚅䓠䓠䣈䓠䓠䓠䓠䔚䞦䓠䓠䣈䓠䓠䓠䓠䓹䎁䓠䓠䣈䓠䓠䓠䓠䔁䔣䓠䓠䣈䓠䓠䓠䓠䔩䗷䓠䓠䣈䓠䓠䓠䓠䔓䓻䓠䓠䣈䓠䓠䓠䓠䙢䌴䓠䓠䣈䓠䓠䓠䓠䛼䕎䓠䓠䣈䓠䓠䓠䓠䙮䖀䓠䓠䣈䓠䓠䓠䓠䝃䜹䓠䓠䣈䓠䓠䓠䓠䖙䑚䓠䓠䣈䓠䓠䓠䓠䗈䜕䓠䓠䣈䓠䓠䓠䓠䔮䛙䓠䓠䣈䓠䓠䓠䓠䔎䠼䓠䓠䣇䓡䓠䓠䓠䔴䒺䓠䓠䣈䓠䓠䓠䓠䕠䜛䓠䓠"
u"䣈䓠䓠䓠䓠䚑䗭䓠䓠䣈䓠䓠䓠䓠䝯䑤䓠䓠䣈䓠䓠䓠䓠䘞䠺䓠䓠䣈䓠䓠䓠䓠䖶䢚䓠䓠䣈䓠䓠䓠䓠䗶䞮䓠䓠䣅䓣䓠䓠䓠䜇䝋䓠䓠䣈䓠䓠䓠䓠䒡䢐䓠䓠䣈䓠䓠䓠䓠䔯䞐䓠䓠䣈䓠䓠䓠䓠䕂䢤䓠䓠䣈䓠䓠䓠䓠䗈䡡䓠䓠䣅䓢䓠䓡䓠䔿䕈䝤䟞䢪䓠䓠䓾䓠䔦䖌䜿䝝䢶䓠䓠䓲䓠䖟䕍䞭䑝䢐䓡䓠䔗䓠䖴䖙䝹䗪䣁䓠䓠䓧䓠䕅䜏䝄䖼䢭䓠䓠䓻䓠䕤䞒䝀䟆䣅䓠䓠䓢䓠䖞䝺䞞䔑䣅䓠䓠䓢䓠䖮䙱䟑䙦䟘䓠䓠䗐䓠䜙䗞䞤䖀䔿䓠䓠䡩䓠䟸䔌䟻䔏䟮䓠䓠䖺䓠䠃䘐䟹䛭䣈䓠䓠䓠䓠䘠䐿䓠䓠䣇䓠䓠䓡䓠䜔䙭䝂䇇䢯䓠䓠䓹䓠䝅䛪䟟䉟䣈䓠䓠䓠䓠䞚䗳䓠䓠䡃䓠䓠䕥䓠䞛䕦䟭䒫䣈䓠䓠䓠䓠䑘"
u"䙡䓠䓠䣇䓡䓠䓠䓠䓊䏽䓠䓠䣈䓠䓠䓠䓠䕙䕮䓠䓠䣈䓠䓠䓠䓠䘉䏆䓠䓠䣈䓠䓠䓠䓠䕦䕳䓠䓠䣈䓠䓠䓠䓠䟊䕶䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䛊䘡䓠䓠䣈䓠䓠䓠䓠䛩䛌䓠䓠䣈䓠䓠䓠䓠䡙䘁䓠䓠䣈䓠䓠䓠䓠䔓䝃䓠䓠䣈䓠䓠䓠䓠䠾䏮䓠䓠䣈䓠䓠䓠䓠䔕䒱䓠䓠䣇䓠䓡䓠䓠䕯䕬䓠䓠䣈䓠䓠䓠䓠䙺䜗䓠䓠䣈䓠䓠䓠䓠䠬䘟䓠䓠䡝䓼䓠䔯䓠䜕䗅䠬䕶䟪䓱䖌䔂䓠䗻䕌䠈䓨䠘䔑䓮䕑䓠䙓䗴䠬䔟䛫䔅䙴䔅䓠䖩䔵䠰䓿䛏䕄䓸䙝䓠䟞䔐䡏䔒䠦䕤䓽䓠䓠䜃䔴䓠䓠䢝䓳䓠䓸䓠䘰䓱䞴䔝䡇䔎䓩䔪䓠䚎䖷䟀䒚䣈䓠䓠䓠䓠䘇䗤䓠䓠䠰䓧䕪䓧䓠䙭䖃䢩䏩䢵䓠䓳䓠䓠䖭䔡䓠䓠䣈䓠䓠"
u"䓠䓠䚮䘮䓠䓠䣈䓠䓠䓠䓠䞿䓴䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䢩䓪䓣䓱䓠䙀䕼䞼䔧䣈䓠䓠䓠䓠䖬䔞䓠䓠䢸䓠䓠䓰䓠䘺䗌䛙䒵䣈䓠䓠䓠䓠䗨䛽䓠䓠䡺䓠䓠䔮䓠䙁䗼䞜䑣䢰䓠䓪䓮䓠䗌䚇䝳䎕䝳䓠䘪䓫䓠䒙䔠䣅䔦䠑䓠䕸䓿䓠䓴䘒䜼䗳䡛䓠䔚䔓䓠䔜䜍䕩䜌䣃䓠䓠䓥䓠䒚䘲䘺䢊䠚䓠䕢䔋䓠䗏䘂䡧䘶䢼䓠䓠䓬䓠䔷䡼䕧䢾䡳䓠䓵䔠䓠䓱䛏䙧䝴䢰䓠䓸䓠䓠䗽䘷䓠䓠䢵䓠䓧䓬䓠䏔䛖䜖䖛䣆䓠䓠䓢䓠䎤䟑䑋䢽䢓䓠䓪䔋䓠䕅䛛䘢䞼䢏䓠䓣䔕䓠䒿䘫䚺䖋䡌䓠䕅䓶䓠䖥䛋䔡䢣䢽䓠䓠䓫䓠䊫䛠䒊䠴䢗䓠䓠䔑䓠䋆䛳䔑䗋䢧䓠䓠䔁䓠䌧䚞䕆䘆䣃䓠䓠䓥䓠䉳䚮䊯䠛䣈䓠䓠䓠䓠䕽䕯䓠䓠"
u"䢖䓠䓯䔃䓠䖈䙴䛱䘋䢝䓠䓠䔋䓠䑀䞯䛎䝟䢿䓠䓡䓩䓠䒗䠱䖬䞱䡐䓠䓠䕘䓠䔰䗅䠜䔾䣈䓠䓠䓠䓠䏯䙛䓠䓠䠒䓠䕱䔄䓠䔹䕜䢎䔅䡷䓠䓥䔭䓠䓎䗗䡊䔿䣈䓠䓠䓠䓠䓴䝽䓠䓠䢑䓠䓠䔗䓠䐽䚌䙍䗁䢼䓠䓠䓬䓠䒝䛷䝓䞟䢴䓠䓠䓴䓠䐙䑍䘱䒬䢦䓠䓠䔂䓠䍛䜛䓳䞣䢾䓠䓠䓪䓠䏔䝋䗳䠇䢿䓠䓠䓩䓠䍏䒠䕻䎛䣁䓠䓠䓧䓠䌨䙴䔔䙱䢁䓠䓠䔧䓠䒤䘞䚕䓒䞹䓠䓠䗯䓠䙠䗮䡃䖈䣈䓠䓠䓠䓠䒥䒅䓠䓠䣈䓠䓠䓠䓠䒏䙻䓠䓠䣆䓠䓠䓢䓠䏟䘢䜃䚊䢴䓠䓠䓴䓠䒚䕌䝭䞩䣅䓠䓠䓣䓠䔋䔿䝊䘆䣂䓠䓠䓦䓠䘿䘾䞓䙀䣈䓠䓠䓠䓠䑔䙯䓠䓠䣇䓠䓠䓡䓠䓱䝴䗰䡻䢦䓠䓠䔂䓠䖴䜻䝀䝲䣈䓠䓠䓠䓠䖯"
u"䙙䓠䓠䢘䓠䔐䓠䓠䕖䔓䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䕲䓠䠶䓠䓠䓠䓠䓠䓠䜸䓠䙰䓠䓠䔉䓥䓠䓠䢡䓠䔇䓠䓠䔣䗭䓠䓠䢰䓠䓡䓰䓧䏛䟏䗀䟼䢋䓠䓢䓱䔊䎑䘪䗑䙙䢍䓠䓡䔏䓫䐖䝜䗅䝵䟘䓠䓷䔿䕙䔗䘪䟁䗙䞧䓠䓵䖽䔏䗜䗕䟱䕃䟉䓠䓪䔭䖈䒦䘇䛯䖁䠝䓠䓣䕘䔑䓤䘶䙥䘡䢂䓠䓪䔉䓳䐤䙝䛺䖞䢴䓠䓣䓠䓱䏏䚩䓠䓠䢉䓠䓮䓠䔑䐦䚇䓠䓠䣆䓠䓢䓠䓠䔌䔉䓠䓠䣂䓠䓦䓠䓠䓦䝟䓠䓠䡔䓠䕉䓠䓫䕬䗗䓠䓠䢌䓠䓭䓠䔏䔀䙄䓠䓠䟇䓠䓠䓠䗡䒫䗙䓠䓠䡪䓠䓠䓠䔾䓴䘵䓠䓠䢂䓠䓣䔐䓳䒵䚶䜋䙽䠠䓠䓡䔍䕚䕯䘧䟒䘃䢒䓠䓱䔄䓢䗩䟬䛽䞑䠕䓠䓼䕋䔌䗑䚼䜛䚉䜎䓠䓲䙤䔄䜺䗬䠈䖔䞴䓠䓠"
u"䕪䕪䗄䗲䞖䕌䞢䓠䓶䖂䕎䘖䙻䝽䚴䠳䓠䕧䓠䓮䘃䗘䓠䓠䢩䓠䓨䓠䓷䘂䙶䓠䓠䠦䓠䖃䓠䓠䘯䘇䓠䓠䟭䓠䓣䓠䖸䖴䕥䓠䓠䢗䓠䓠䓠䔑䔏䚦䓠䓠䢝䓠䓠䓠䔋䗜䙊䓠䓠䢡䓠䓻䓠䓬䙝䚃䓠䓠䣄䓠䓤䓠䓠䗇䕄䓠䓠䡻䓠䔭䓠䓠䓮䕏䓠䓠䝣䓠䙅䓠䓠䔜䓋䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䟿䓠䖩䓠䓠䕈䖺䓠䓠䙭䓠䜻䓠䓠䓺䓾䓠䓠䞼䓠䗬䓠䓠䖙䔯䓠䓠䚲䓠䛶䓠䓠䔠䓰䓠䓠䠠䓠䖈䓠䓠䔌䔂䓠䓠䢭䓠䓻䓠䓠䕁䔲䓠䓠䣈䓠䓠䓠䓠䖷䓨䓠䓠䠽䓠䕫䓠䓠䔾䔦䓠䓠䣈䓠䓠䓠䓠䕇䔓䓠䓠䣃䓠䓥䓠䓠䕑䘘䓠䓠䢰䓠䓸䓠䓠䗖䔦䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䠚䓠䖎䓠䓠䔒䔖䓠䓠"
u"䢚䓠䔎䓠䓠䔴䕴䓠䓠䢽䓠䓫䓠䓠䔺䚈䓠䓠䢑䓠䔗䓠䓠䔳䓘䓠䓠䠯䓠䓠䓳䕦䓱䒧䟡䗻䞪䓠䓠䓬䗲䔐䗩䝈䞝䞠䓠䓠䓧䘁䓣䘁䚢䜢䡊䓠䓠䓤䕚䓰䛀䝘䛕䡲䓠䓠䔴䓢䓯䞔䚍䝩䢍䓠䓠䔙䓢䐍䐫䛶䒜䢎䓠䓠䓳䔇䕰䜃䝮䙆䠷䓠䓠䓠䕱䔎䚑䓠䓠䠮䓠䓠䓣䕸䔞䚖䞰䙼䞽䓠䓠䓢䗩䓔䖲䘅䙵䛲䓠䓠䓡䚵䔎䖝䞁䞽䟈䓠䓠䓥䗛䔼䘷䟗䙤䝟䓠䓠䓦䙃䔡䗠䛌䔤䙼䓠䓠䓣䜪䔋䕲䜸䖆䝭䓠䓠䓢䘸䓵䗶䚯䡖䡽䓠䓠䔒䓸䓢䚬䙏䜒䣈䓠䓠䓠䓠䖯䐾䓠䓠䣈䓠䓠䓠䓠䒙䒴䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣆䓠䓢䓠䓠䗀䖤䓠䓠䣈䓠䓠䓠䓠䚳䜆䓠䓠䣈䓠䓠䓠䓠䗅䛶䓠䓠䣈䓠䓠䓠䓠䓊䘨䓠䓠䢤䓠䔄䓠䓠䔡"
u"䓵䓠䓠䣈䓠䓠䓠䓠䖔䖞䓠䓠䢖䓠䓠䔒䓠䖈䑟䞓䏕䢾䓠䓠䓪䓠䓌䗑䠌䑕䡴䓠䓠䔴䓠䗖䑨䝤䕦䣈䓠䓠䓠䓠䒸䏫䓠䓠䣈䓠䓠䓠䓠䑡䛜䓠䓠䣁䓠䓠䓧䓠䘞䑚䟹䉾䣈䓠䓠䓠䓠䘪䘕䓠䓠䢪䓠䓢䓼䓠䕻䖅䝒䖂䣈䓠䓠䓠䓠䕆䑦䓠䓠䢿䓠䓠䓩䓠䑳䚁䛸䓋䣈䓠䓠䓠䓠䒷䞢䓠䓠䢄䓠䓠䔤䓠䓭䕤䜔䖘䣈䓠䓠䓠䓠䕓䟋䓠䓠䣂䓠䓠䓦䓠䒕䜫䙸䚺䢷䓠䓠䓱䓠䗇䟴䟻䜴䣈䓠䓠䓠䓠䔤䖹䓠䓠䣅䓠䓠䓣䓠䕬䝁䣈䓑䣈䓠䓠䓠䓠䛸䜶䓠䓠䣀䓠䓠䓨䓠䘤䕓䝅䟶䣈䓠䓠䓠䓠䘝䞶䓠䓠䣂䓠䓠䓦䓠䚊䜡䟏䝴䢋䓠䓧䔖䓠䌂䚮䓠䠳䢺䓠䓪䓥䓠䑁䚬䚹䡑䢴䓠䓠䓴䓠䎚䚵䜊䔋䣈䓠䓠䓠䓠䋳䗯䓠䓠䡬䓠䔀"
u"䔜䓠䓴䚁䞳䖄䟚䓠䓠䗎䓠䏃䔟䔇䕨䣈䓠䓠䓠䓠䓚䕬䓠䓠䡐䓠䓠䕘䓠䒂䟼䒀䟔䢓䓠䓠䔕䓠䍪䜛䑼䙮䢷䓠䓢䓯䓠䏸䠍䘒䠧䣈䓠䓠䓠䓠䍁䖝䓠䓠䣈䓠䓠䓠䓠䌧䟀䓠䓠䣈䓠䓠䓠䓠䐩䡸䓠䓠䣄䓠䓠䓤䓠䍜䟈䢫䗑䣄䓠䓠䓤䓠䋲䘣䢴䐚䣈䓠䓠䓠䓠䋦䐆䓠䓠䢻䓠䓠䓭䓠䕻䐦䢧䐄䣂䓠䓠䓦䓠䐞䔔䢃䙌䣈䓠䓠䓠䓠䓢䗑䓠䓠䢖䓠䓠䔒䓠䔖䐒䜈䘧䣄䓠䓤䓠䓠䔝䔇䓠䓠䣈䓠䓠䓠䓠䑢䘤䓠䓠䣈䓠䓠䓠䓠䒺䒅䓠䓠䣈䓠䓠䓠䓠䑈䖞䓠䓠䣂䓠䓠䓦䓠䖠䗴䢶䕽䣈䓠䓠䓠䓠䎈䙋䓠䓠䣇䓠䓠䓡䓠䐕䝑䋄䠪䣇䓠䓡䓡䓠䔿䜣䙢䡲䢦䓠䓠䔂䓠䗣䗀䟭䚢䠽䓠䓠䕫䓠䔿䘊䙸䛬䣈䓠䓠䓠䓠䓙䘒䓠䓠"
u"䢱䓠䓠䓷䓠䎝䙗䖮䜢䣈䓠䓠䓠䓠䔖䙵䓠䓠䣈䓠䓠䓠䓠䐂䝣䓠䓠䣈䓠䓠䓠䓠䐨䚊䓠䓠䣈䓠䓠䓠䓠䐀䞽䓠䓠䣈䓠䓠䓠䓠䒤䟯䓠䓠䣈䓠䓠䓠䓠䐻䜎䓠䓠䣈䓠䓠䓠䓠䔎䠼䓠䓠䣈䓠䓠䓠䓠䕚䞜䣆䒦䣇䓠䓡䓠䓠䒹䛱䓠䓠䠹䓠䔃䕌䓠䓎䛸䝗䙟䢾䓠䓠䓪䓠䔿䚢䟭䝑䣈䓠䓠䓠䓠䊆䜉䓠䓠䢢䓠䓠䔆䓠䑁䔉䙰䗝䡰䓠䓴䔤䓠䓼䘪䙑䜇䢰䓠䓠䓸䓠䏈䗆䗅䜀䣀䓠䓢䓦䓠䒈䝛䚡䗳䣈䓠䓠䓠䓠䒶䙷䓠䓠䣈䓠䓠䓠䓠䔫䟈䓠䓠䣁䓠䓠䓧䓠䍈䕢䔱䢛䠎䓠䓴䖆䓠䖠䖓䠏䕓䡂䓠䓭䕙䓠䒵䗯䟹䓭䢯䓠䓠䓹䓠䕷䗱䡇䕠䞔䓠䓠䘔䓠䗳䕛䜼䕷䘁䓠䓠䞧䓠䝟䙴䞷䚪䡍䓠䓥䕖䓠䕪䗗䟴䗂䡂䓠䓫䕛䓠䔽"
u"䗋䟘䕖䢎䓠䓢䔘䓠䓝䛆䞲䗲䢼䓠䓠䓭䓠䔼䗔䚤䠯䣈䓠䓠䓠䓠䓑䙴䓠䓠䢶䓠䓠䓲䓠䖵䛐䢈䗪䢡䓠䓠䔇䓠䖩䛯䟗䗃䢡䓠䔇䓠䓠䑗䙍䓠䓠䣅䓠䓣䓠䓠䌌䜉䓠䓠䣆䓠䓢䓠䓠䔓䙄䓠䓠䢈䓠䔠䓠䓠䕫䗕䓠䓠䣈䓠䓠䓠䓠䒤䕈䓠䓠䣈䓠䓠䓠䓠䒂䛛䓠䓠䣈䓠䓠䓠䓠䖇䘀䓠䓠䣈䓠䓠䓠䓠䙃䝍䓠䓠䢺䓠䓮䓠䓠䖏䖣䓠䓠䠏䓠䖙䓠䓠䕕䖮䓠䓠䞭䓠䓠䗻䓠䗶䕲䛏䗱䢣䓠䓠䔅䓠䔡䔂䜃䖬䡺䓠䓠䔮䓠䕽䓻䠄䔟䢸䓠䓠䓰䓠䓸䓰䛙䎿䠤䓠䓠䖄䓠䙠䔃䠉䘸䢆䓠䓠䔢䓠䕋䔖䟖䓴䢳䓠䓠䓵䓠䓼䓵䜰䙏䣄䓠䓠䓤䓠䓭䓷䟃䈾䢜䓠䓠䔌䓠䔦䔕䛖䙟䢲䓠䓠䓶䓠䔡䓙䟣䏓䣈䓠䓠䓠䓠䓦䓥䓠䓠䢤䓠䓠"
u"䔄䓠䔣䓏䞃䐻䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓩䓹䓠䓠䣈䓠䓠䓠䓠䓳䓊䓠䓠䣈䓠䓠䓠䓠䓼䔽䓠䓠䣈䓠䓠䓠䓠䕃䓖䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓰䓬䓠䓠䣈䓠䓠䓠䓠䒭䓓䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䔳䓌䓠䓠䣈䓠䓠䓠䓠䓢䕞䓠䓠䣂䓠䓦䓠䓠䔆䓭䓠䓠䢷䓠䓠䓱䓠䔇䓻䝅䘸䣅䓠䓠䓣䓠䓧䓯䚼䡏䣈䓠䓠䓠䓠䓛䓹䓠䓠䣇䓠䓠䓡䓠䓔䑮䗕䄗䢳䓠䓠䓵䓠䔃䔆䝆䟈䢷䓠䓠䓱䓠䓪䔤䡅䙶䣈䓠䓠䓠䓠䓣䓪䓠䓠䢎䓠䓠䔚䓠䒸䖊䚏䜅䣂䓠䓢䓤䓠䓨䒮䜝䠑䢜䓠䓧䔅䓠䓳䓤䟒䖬䢻䓠䓠䓭䓠䓬䒱䛡䕚䣆䓠䓠䓢䓠䓥䔏䙗䑚䣆䓠䓠䓢䓠䑜䖢䝡䟠䣈䓠䓠䓠䓠䓙䔂䓠䓠"
u"䢭䓠䓠䓻䓠䓣䖈䙺䑰䣃䓠䓠䓥䓠䒎䕷䛕䟦䣈䓠䓠䓠䓠䓡䓧䛇䠾䣈䓠䓠䓠䓠䓸䔛䓠䓠䣇䓠䓠䓡䓠䓮䒾䝐䘱䣈䓠䓠䓠䓠䓥䓘䓠䓠䣈䓠䓠䓠䓠䓏䓅䓠䓠䣆䓠䓠䓢䓠䏺䏧䕮䕝䣈䓠䓠䓠䓠䒺䓺䓠䓠䣈䓠䓠䓠䓠䓒䒁䓠䓠䢽䓠䓠䓫䓠䓯䓾䚘䡢䣈䓠䓠䓠䓠䓢䒿䓠䓠䣈䓠䓠䓠䓠䓨䒹䓠䓠䣈䓠䓠䓠䓠䓤䓘䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓩䓋䓠䓠䣈䓠䓠䓠䓠䓥䔆䓠䓠䣈䓠䓠䓠䓠䒢䓙䓠䓠䢮䓠䓠䓺䓠䕮䔍䠬䙇䣈䓠䓠䓠䓠䓠䔄䓠䓠䞔䓠䕧䖍䓠䘳䔍䢏䕴䣈䓠䓠䓠䓠䒣䔑䓠䓠䡾䓠䓠䔪䓠䕫䑂䟽䔾䖺䖄䝊䓠䓠䕋䕅䓠䓠䚃䚮䕁䓶䓠䑷䖱䡎䖻䘠䝻䓠䓭䓠䏻䖮䠶䋘䗕䟉䓩䓠䓠䏜"
u"䒡䓠䓠䔌䢗䓥䓠䓠䈭䐡䓠䓠䚹䛨䓢䓤䓠䏂䚸䞑䞞䕽䠪䓢䓠䓠䎐䘥䓠䓠䜬䙼䓠䓠䓠䐥䙽䓠䓠䘭䝻䓠䓠䓠䎕䖿䓠䓠䜑䚗䓠䓠䓠䎱䗆䓠䓠䟏䗗䓢䓠䓠䏆䖢䓠䓠䜣䙛䓧䔄䓠䓈䖂䢪䕃䖴䟪䓠䓪䓠䏺䘠䝹䟋䗱䘕䓲䙰䓠䜦䖣䢃䕕䖦䝝䓶䕯䓠䖤䖤䡎䓵䖽䟜䓯䓠䓠䖨䕱䓠䓠䘼䜜䔰䓠䓠䏝䖝䓠䓠䘀䛛䖭䓠䓠䔨䔓䓠䓠䟯䓠䕿䔚䓠䒝䛃䖇䟰䡘䓠䓵䔲䓩䑗䜖䘉䛅䣀䓠䓠䓨䓠䏛䟓䚚䛫䢊䓠䓸䓳䓳䍥䙖䔳䛦䡞䓠䓠䔶䓴䑄䜞䔤䟹䡭䓠䔬䓠䓯䏕䙵䓠䓠䢠䓠䔈䓠䓠䍞䚴䓠䓠䢿䓠䓠䓠䓩䎌䛕䓠䓠䢸䓪䓠䓥䓠䑠䛩䗏䑽䢊䔛䓠䓣䓠䏹䘼䞩䞝䠠䖈䓠䓠䓠䍤䗢䓠䓠䢃䔡䓠䓤䓠䑬䛜䗱䢢䣆䓢䓠"
u"䓠䓠䋊䜕䓠䓠䢩䓹䓠䓦䓠䏖䛛䚞䝚䢺䓮䓠䓠䓠䎿䚃䓠䓠䡳䔵䓠䓠䓠䎬䙣䓠䓠䠂䖟䓠䓨䓠䓎䓾䢮䏾䢏䔙䓠䓠䓠䓸䚩䓠䓠䝁䙞䓠䓩䓠䑬䘫䜔䞡䠽䕧䓠䓣䓠䐰䘫䡌䛃䡧䔾䓣䓠䓠䒷䙪䓠䓠䢻䓧䓠䓧䓠䔆䘨䟅䝾䡪䔼䓠䓢䓠䑼䘷䕴䢡䞂䘞䓨䓠䓠䖤䗲䓠䓠䗢䞾䓨䓠䓠䗐䙤䓠䓠䛔䚤䓬䔄䓠䖍䙅䢃䖥䓠䠒䓾䕸䓠䟢䖮䡮䕳䠋䕹䓥䓿䓠䓑䘙䠷䖧䜢䙴䓲䓠䓠䔿䕥䓠䓠䜫䕟䗮䓰䓠䔉䗑䡒䑚䛲䗾䕠䔘䓠䘼䗌䢑䕋䢈䓠䓬䔈䓬䐗䛖䘅䝷䢦䓠䓠䓠䔂䐒䛾䓠䓠䢳䓮䓠䓧䓠䍄䚄䔏䣇䟡䗇䓠䓠䓠䎬䔞䓠䓠䢵䓳䓠䓠䓠䍹䗗䓠䓠䣄䓢䓠䓢䓠䏘䙁䞖䞘䣈䓠䓠䓠䓠䐯䡟䓠䓠䢱䓨䓠䓯䓠䒔䟏䘄䡳"
u"䡵䔉䓠䔉䓠䓇䖭䟫䖧䡩䔺䓠䓥䓠䒁䘩䡪䚇䢼䓬䓠䓠䓠䑙䘍䓠䓠䣈䓠䓠䓠䓠䓅䓈䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓃䔥䓠䓠䣈䓠䓠䓠䓠䔔䔄䓠䓠䢷䓠䓱䓠䓠䓒䓽䓠䓠䡿䓠䓲䔗䓠䓍䕒䙳䕬䡆䓠䕢䓠䓠䒩䚀䓠䓠䣈䓠䓠䓠䓠䓘䛛䓠䓠䢷䓠䓱䓠䓠䔌䞗䓠䓠䔾䓠䡪䓠䓠䓠䓱䓠䓠䙹䓠䜯䓠䓠䓩䓩䓠䓠䜕䓠䚓䓠䓠䓶䓤䓠䓠䜣䓠䚅䓠䓠䓮䓯䓠䓠䠹䓠䕯䓠䓠䕲䓕䓠䓠䡈䓠䕠䓠䓠䓠䖪䓠䓠䣈䓠䓠䓠䓠䔴䛙䓠䓠䣁䓠䓧䓠䓠䎜䖏䓠䓠䣈䓠䓠䓠䓠䔐䗖䓠䓠䣈䓠䓠䓠䓠䓎䠜䓠䓠䣇䓡䓠䓠䓠䔄䑦䓠䓠䣄䓤䓠䓠䓠䔁䗍䞓䞳䣈䓠䓠䓠䓠䒫䘎䓠䓠䣆䓢䓠䓠䓠䗉䙔䓠䓠䣆䓡䓠䓡䓡䓛"
u"䝻䘱䢎䣈䓠䓠䓠䓠䗱䟏䓠䓠䣈䓠䓠䓠䓠䓩䓠䓠䓠䣈䓠䓠䓠䓠䔝䖡䓠䓠䣂䓠䓠䓦䓠䖋䓳䝌䟱䣈䓠䓠䓠䓠䜨䒫䓠䓠䣈䓠䓠䓠䓠䞖䗙䓠䓠䣈䓠䓠䓠䓠䚵䝞䓠䓠䢹䓠䓠䓯䓠䟅䘙䠢䜇䣈䓠䓠䓠䓠䓫䌘䓠䓠䣈䓠䓠䓠䓠䔅䕝䓠䓠䣄䓤䓠䓠䓠䗐䐮䓠䓠䣇䓡䓠䓠䓠䖯䘐䓠䓠䣈䓠䓠䓠䓠䓻䓌䓠䓠䣈䓠䓠䓠䓠䔟䙝䓠䓠䣈䓠䓠䓠䓠䔄䡃䓠䓠䣈䓠䓠䓠䓠䒇䜼䓠䓠䣇䓡䓠䓠䓠䕾䛾䓠䓠䣆䓡䓠䓠䓠䗦䠊䗯䢢䣈䓠䓠䓠䓠䒕䠓䓠䓠䣈䓠䓠䓠䓠䕨䡠䓠䓠䣈䓠䓠䓠䓠䞯䜘䓠䓠䣈䓠䓠䓠䓠䝿䏢䓠䓠䣈䓠䓠䓠䓠䜳䙀䓠䓠䣈䓠䓠䓠䓠䙖䟺䓠䓠䟽䖖䓪䓪䓠䗓䗵䟉䚕䢾䓪䓠䓠䓠䙂䚝䓠䓠䢳䓠䓠"
u"䓠䓵䒂䚸䓠䓠䢾䓧䓠䓢䓠䔔䖴䝣䘱䡬䔝䓠䓼䓣䔈䗱䜴䜁䢿䓢䓠䓨䓠䖡䘔䞴䖳䢛䓢䓠䔋䓠䕼䕄䝽䖥䛌䓠䓠䛜䓠䛓䖦䞔䘖䢻䓠䓠䓭䓠䗈䖫䞶䕹䡝䓠䓠䕋䓠䛯䘙䟋䖞䢇䓼䓠䔀䓤䕅䛱䛾䝎䢿䓧䓠䓢䓠䕕䞝䟐䝳䞽䖳䓠䔁䓶䕽䝌䞖䞠䢸䓢䓠䓭䓠䔨䝅䝜䞷䢚䓢䓠䔌䓠䗅䚔䞩䓨䢷䓮䓠䓣䓠䕜䜏䝖䟟䣅䓡䓠䓢䓠䕶䜹䞧䗿䢛䓠䓠䔍䓠䠬䗭䠶䛗䗂䓠䓠䟦䓠䞵䜜䟡䝁䜞䓠䓠䚊䓠䟳䚅䟷䜫䘟䓠䓠䞉䓠䠌䌞䠙䋌䣂䓠䓠䓦䓠䞛䙈䟦䉨䞀䓠䓠䘨䓠䟕䕂䠀䓅䢻䓠䓠䓭䓠䠕䘂䟇䉇䡱䓠䓠䔷䓠䝇䖵䠼䏤䟾䓰䖑䓠䓨䕵䕻䓠䓠䢥䔃䓠䓠䓠䓙䛇䓠䓠䣈䓠䓠䓠䓠䔻䜟䓠䓠䣈䓠䓠䓠䓠䕫䘚䓠䓠"
u"䣇䓠䓡䓠䓠䔪䓹䓠䓠䣈䓠䓠䓠䓠䓇䐘䓠䓠䣈䓠䓠䓠䓠䖋䓭䓠䓠䣈䓠䓠䓠䓠䘫䗕䓠䓠䣈䓠䓠䓠䓠䟍䑦䓠䓠䣇䓡䓠䓠䓠䝂䗢䓠䓠䣈䓠䓠䓠䓠䠓䏀䓠䓠䣆䓢䓠䓠䓠䛮䞖䓠䓠䣈䓠䓠䓠䓠䡆䗿䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣆䓠䓢䓠䓠䖞䛫䓠䓠䣈䓠䓠䓠䓠䠨䗝䓠䓠䝃䕗䓳䗔䓧䛦䕡䠰䕄䞫䓴䖙䔢䓭䕳䕄䝟䕇䕁䖦䓠䞞䓤䠁䓺䠸䓶䞾䖚䓠䔰䓠䙯䖂䟈䓤䢰䓪䓠䓨䓦䕛䗧䗾䑫䢁䓲䓠䔍䓨䘴䖱䞛䓡䙬䓳䙿䕷䓳䘅䔁䠼䓱䚁䔕䛲䓠䓠䔝䔊䓠䓠䢢䔆䓠䓠䓠䛴䕳䓠䓠䞱䔖䓠䗁䓠䝼䓿䢇䖆䠮䔅䔱䔅䓠䘱䖹䠨䕴䡟䔀䓠䔩䓠䙧䗌䝤䔋䢡䓳䓠䓪䓪䘿䗊䠞䜎䣀䓠䓠䓤䓤䗀䘸䙶䡲䢐䔁䓠䓷䓠䔯"
u"䘭䜭䕹䢯䓦䓠䓳䓠䗢䖍䟰䔵䣆䓠䓠䓢䓠䖫䗺䡅䛏䢬䓠䓠䓼䓠䗽䚌䞆䗘䡜䓠䓠䕌䓠䘈䔻䞭䋴䚰䛰䓨䓠䓠䝢䕩䓠䓠䠫䕽䓠䓠䓠䖸䖸䓠䓠䟡䖺䓭䓠䓠䜘䔕䓠䓠䢌䔅䓶䓠䓠䙳䙍䓠䓠䢁䓠䓠䓠䔧䐱䙵䓠䓠䟨䔲䕡䓠䓬䕹䖒䓠䓠䡸䔰䓠䓠䓠䔈䗢䓠䓠䣄䓠䓠䓠䓤䕨䗊䓠䓠䜁䙳䔇䓠䓭䜥䗙䓠䓠䛐䔫䚅䓠䓨䕆䖂䓠䓠䙋䓠䜼䓠䔁䔠䔾䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䢹䓠䓯䓠䓠䘭䔄䓠䓠䢒䓠䔖䓠䓠䙟䖪䓠䓠䢾䓠䓧䓣䓠䘹䖬䎷䢛䣈䓠䓠䓠䓠䓩䔚䓠䓠䣈䓠䓠䓠䓠䓢䓖䓠䓠䣈䓠䓠䓠䓠䘚䚞䓠䓠䣈䓠䓠䓠䓠䝂䗽䓠䓠䟕䓠䖲䔁䓠䔔䖢䛻䙲䢂䓠䓻䔋䓠䔜䛙䘧䝇䢹䓠䓠䓯䓠䏊䟧䖩䡚䢱䓠䓡"
u"䓵䓠䋤䙴䓊䛕䢝䓠䓤䔇䓠䎉䚨䙃䙌䡎䓠䓶䕄䓠䔫䘕䟈䔽䣈䓠䓠䓠䓠䓙䓧䓠䓠䣃䓠䓥䓠䓠䑆䛾䓠䓠䢕䓠䔓䓠䓠䕘䙈䓠䓠䢷䓠䓠䓱䓠䏩䗫䚧䖷䣆䓠䓠䓢䓠䍼䘝䛡䗐䢾䓠䓠䓪䓠䓌䕫䞊䒩䣇䓠䓠䓡䓠䔨䖁䟷䓱䡦䓠䓠䕂䓠䘳䖱䞬䗓䢽䓠䓠䓫䓠䖢䚄䠜䍗䣈䓠䓠䓠䓠䚑䚩䓠䓠䢶䓠䓠䓲䓠䞂䖕䡖䚱䣇䓠䓠䓡䓠䓀䞠䚂䡋䣆䓠䓠䓢䓠䏛䜘䏲䢙䢥䓠䓠䔃䓠䓘䠲䗙䢧䢨䓠䓠䔀䓠䕧䚟䞆䜓䣃䓠䓠䓥䓠䕽䛊䠏䜙䣇䓠䓠䓡䓠䒕䚭䖲䢲䣂䓠䓠䓦䓠䕆䗏䡓䗀䞸䓠䓬䗤䓠䘦䙄䟸䖌䢄䓠䓤䔠䓠䑑䜹䘤䞹䢻䓠䓭䓠䓠䓟䙵䓠䓠䢮䓠䓧䓴䓠䚈䛓䟆䙬䝘䓠䘣䔍䓠䓴䔹䡷䓏䡚䓠䔽䓱䓠䓱䕪䝼䙮"
u"䡺䓠䓠䔮䓠䒸䗨䠛䖹䢯䓠䓠䓹䓠䑓䚁䖌䙨䢱䓠䓠䓷䓠䐯䏤䑤䘒䣄䓠䓠䓤䓠䏊䖈䜋䠠䡕䓠䓠䕓䓠䗁䘬䟕䘀䢹䓠䓠䓯䓠䓮䗘䏇䡲䣁䓠䓧䓠䓠䔅䓶䓠䓠䣈䓠䓠䓠䓠䓉䝹䓠䓠䢖䓠䔒䓠䓠䓻䓜䓠䓠䗱䓠䞷䓠䓠䔌䓠䓠䓠䝃䓠䙥䓠䓠䓱䓗䓠䓠䠖䓠䖒䓠䓠䕃䓫䓠䓠䣀䓠䓨䓠䓠䕄䗛䓠䓠䢍䓠䔛䓠䓠䘱䕈䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䟗䓠䓬䖃䔢䔹䚌䞸䖈䢚䓠䓤䓿䓪䍫䝊䗷䝷䢱䓠䓢䓬䓩䎖䞭䗟䞺䢗䓠䓢䓻䓴䋜䕍䓥䔐䠖䓠䓥䔪䕃䐐䗏䜬䔎䢋䓠䓦䔕䓣䖺䠴䜎䞉䢵䓠䓠䓦䓬䔹䠴䠛䜓䢿䓠䓠䓩䓠䕜䢎䝫䝎䢕䓠䓣䔅䓫䔜䠯䘵䠚䠚䓠䓯䕠䓿䕺䙈䜯䙖䡘䓠䓨䔙䔏䒜䙈䚦䙓䢛䓠䓬䓠䔀䔏"
u"䛥䓠䓠䠎䓠䕽䓠䓽䘤䕗䓠䓠䣂䓠䓣䓠䓣䔘䙱䓠䓠䢜䓠䔁䓠䓫䕿䜎䓠䓠䡗䓠䕊䓠䓧䖟䖸䓠䓠䢪䓠䓱䓠䓭䓽䘃䓠䓠䠼䓠䕨䓠䓤䓹䗕䓠䓠䢍䓠䔊䓠䓱䒽䖩䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䢱䓠䓠䓠䓷䏗䚡䓠䓠䢥䓠䓹䓠䓪䒟䘩䓠䓠䡎䓠䓠䓠䕚䖔䘢䓠䓠䣈䓠䓠䓠䓠䓟䓝䓠䓠䣇䓠䓡䓠䓠䓾䜖䓠䓠䢱䓠䓷䓠䓠䘋䕎䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䝋䓠䗮䕏䓠䘾䖶䞂䚮䛝䓠䓩䚒䔏䝺䗯䡃䗌䠄䓠䓩䕞䔝䗬䗣䝿䘢䠻䓠䔏䔾䓠䜘䚪䟭䘻䠴䓠䕥䓠䓯䘮䖵䓠䓠䡴䓠䔊䓠䔊䘐䔶䓠䓠䢸䓠䓠䓠䓰䚻䕳䓠䓠䠷䓠䔠䓠䔱䚝䕶䓠䓠䟬䓠䖼䓠䓠䕔䗅䓠䓠䖰䓠䟸䓠䓠䓛䓲䓠䓠䜖䓠䚒䓠䓠䔋䔌䓠䓠䢡䓠䔇"
u"䓠䓠䔷䗤䓠䓠䡖䓠䕒䓠䓠䖈䖌䓠䓠䞛䓠䘍䓠䓠䓗䓳䓠䓠䢧䓠䔁䓠䓠䔪䖬䓠䓠䢚䓠䓠䓧䔈䏢䚎䛑䙝䡟䓠䓠䓩䕀䒌䙯䟗䚤䞦䓠䓠䓬䗷䓥䗳䝜䙧䠲䓠䓠䓪䕭䔀䚁䞘䙫䡂䓠䓮䕊䓮䓏䘫䜲䘐䡹䓠䓠䔃䔌䕵䛱䞀䙖䟹䓠䓠䓠䖯䔺䖵䓠䓠䢂䓠䓩䓠䔝䔽䚋䓠䓠䣆䓠䓢䓠䓠䕖䔥䓠䓠䣇䓠䓡䓠䓠䕍䚸䓠䓠䣈䓠䓠䓠䓠䕐䖰䓠䓠䢡䓠䔇䓠䓠䕼䕨䓠䓠䢢䓠䔆䓠䓠䔒䒼䓠䓠䠂䓠䖦䓠䓠䕝䕖䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䟹䓠䓠䓡䖮䔋䙅䞸䙩䡟䓠䓠䓤䕆䔠䛛䞅䜜䜜䓠䓠䓢䚊䔜䖪䞰䛲䟵䓠䓠䓤䖯䕅䙥䞤䚌䞤䓠䓠䓧䗽䔴䗷䟿䕢䙫䓠䓠䓡䜼䓿䕛䞨䍤䝎䓠䓠䓩䙐䓯䖩䟫䖈䡷䓠䓠䓻䔖䒷䛐䙨䝼"
u"䢻䓠䓭䓠䓠䕠䓝䓠䓠䣈䓠䓠䓠䓠䓩䓗䓠䓠䣈䓠䓠䓠䓠䕷䕷䓠䓠䣈䓠䓠䓠䓠䖞䖊䓠䓠䣈䓠䓠䓠䓠䚄䙯䓠䓠䡴䓠䓤䔰䓠䕲䒼䞿䕞䢸䓠䓠䓰䓠䘩䖴䢔䐒䢦䓠䓠䔂䓠䕣䐬䞨䓨䣀䓠䓢䓦䓠䓏䖦䞾䓽䟦䓠䓠䗂䓠䗫䖠䞀䙱䢲䓠䓠䓶䓠䓶䏥䟭䑿䢵䓠䓳䓠䓠䕸䕦䓠䓠䣈䓠䓠䓠䓠䓉䓲䓠䓠䣈䓠䓠䓠䓠䗡䎢䓠䓠䢿䓠䓠䓩䓠䕺䚋䞔䗣䣈䓠䓠䓠䓠䔪䔵䓠䓠䢜䓠䓠䔌䓠䔐䕭䚌䚮䣅䓠䓠䓣䓠䑪䙧䛫䆋䢶䓠䓠䓲䓠䔭䔫䠰䔱䢖䓠䓩䔉䓠䓪䚝䘾䙌䢲䓠䓠䓶䓠䒴䠁䝱䐴䣃䓠䓥䓠䓠䐳䛑䓠䓠䣅䓠䓠䓣䓠䓩䟵䜼䟲䣄䓠䓠䓤䓠䎫䜟䛥䗦䢢䓠䓦䓿䓠䑧䜂䛺䜧䣄䓠䓠䓤䓠䒫䚗䞮䝚䢾䓠䓠䓪䓠䒼"
u"䗬䜩䇣䣈䓠䓠䓠䓠䔡䟂䓠䓠䣆䓠䓠䓢䓠䖘䛅䛟䠻䣈䓠䓠䓠䓠䙡䞚䓠䓠䢼䓠䓠䓬䓠䚌䝏䟼䜬䣈䓠䓠䓠䓠䛇䜩䓠䓠䣃䓠䓠䓥䓠䙦䖛䟏䝴䢞䓠䓠䔊䓠䓾䘞䛂䞇䢼䓠䓥䓧䓠䓫䑞䝒䗅䢛䓠䓠䔍䓠䓀䒀䙓䒬䣅䓠䓠䓣䓠䓀䕛䞃䞫䣈䓠䓠䓠䓠䒟䌼䓠䓠䢢䓠䓳䓳䓠䒜䑫䞪䐪䣇䓠䓠䓡䓠䓦䓐䛞䠻䣈䓠䓠䓠䓠䓝䓲䓠䓠䣃䓠䓠䓥䓠䓹䔍䢪䗕䢘䓠䓠䔐䓠䔼䓏䛥䙂䣂䓠䓠䓦䓠䔭䓵䙪䡸䢬䓠䓠䓼䓠䓎䔴䞅䞾䣄䓠䓠䓤䓠䓔䓧䜅䊰䣈䓠䓠䓠䓠䓍䔄䓠䓠䣅䓠䓠䓣䓠䒋䗐䝿䟃䢺䓠䓠䓮䓠䐿䗲䗤䚻䣆䓠䓠䓢䓠䑍䔞䝮䟕䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓅䒏䓠䓠䣈䓠䓠䓠䓠䎮䌦䓠䓠䣇䓠䓠"
u"䓡䓠䒄䒎䟷䉼䢲䓠䓠䓶䓠䔏䕠䜡䜼䣈䓠䓠䓠䓠䔂䓾䓠䓠䣈䓠䓠䓠䓠䓟䓨䓠䓠䣆䓠䓠䓢䓠䓢䕖䜓䠒䣇䓠䓠䓡䓠䓝䑪䙙䡿䣈䓠䓠䓠䓠䓤䒿䓠䓠䣈䓠䓠䓠䓠䓥䓰䛳䠣䣈䓠䓠䓠䓠䓤䓔䜧䓤䠑䓠䓠䖗䓠䖹䕺䛵䘶䢯䓠䓠䓹䓠䔢䔚䚕䖃䢾䓠䓠䓪䓠䓧䓧䠢䔹䢕䓠䓠䔓䓠䕦䓓䞭䗹䢾䓠䓠䓪䓠䓱䔡䟃䈾䣈䓠䓠䓠䓠䓢䓙䓠䓠䢷䓠䓠䓱䓠䔈䓎䟚䐟䣄䓠䓠䓤䓠䓳䓞䖠䒺䣈䓠䓠䓠䓠䓡䓟䓠䓠䢢䓠䓠䔆䓠䔾䓌䞂䐩䣄䓠䓠䓤䓠䓰䓐䟇䉃䣈䓠䓠䓠䓠䔖䓺䓠䓠䣈䓠䓠䓠䓠䓥䓌䓠䓠䣈䓠䓠䓠䓠䒷䔳䓠䓠䣈䓠䓠䓠䓠䓤䓌䓠䓠䣈䓠䓠䓠䓠䓂䒪䓠䓠䢿䓠䓩䓠䓠䒖䒿䓠䓠䢢䓠䓠䔆䓠䕾䒍䟫䍴"
u"䣈䓠䓠䓠䓠䓤䔣䓠䓠䣈䓠䓠䓠䓠䓘䓅䓠䓠䢾䓠䓠䓪䓠䔊䓅䣄䒇䞢䓠䔲䖴䓠䗪䔇䡖䕘䡙䓠䓠䕏䓠䕪䒞䞬䔁䢾䓠䓠䓪䓠䓃䑼䞝䓻䢩䓠䓠䓿䓠䔞䓱䞣䖞䣂䓠䓠䓦䓠䔋䓑䠶䌪䢌䓠䓠䔜䓠䗟䖃䣃䔏䣈䓠䓠䓠䓠䓳䔣䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䓣䒻䓠䓠䣈䓠䓠䓠䓠䓦䔀䓠䓠䢻䓠䓠䓭䓠䔚䕉䠦䖥䡦䓠䔜䔆䓠䓤䛓䞍䓧䡆䓠䓠䕢䓠䏬䚦䔄䛞䢝䓠䓠䔋䓠䐺䛓䘲䜠䢽䓠䓠䓫䓠䎬䟈䕊䟣䢹䓠䓠䓯䓠䌞䕴䔟䘛䡠䓠䓥䕄䓠䐳䚛䚩䚨䣃䓠䓥䓠䓠䐉䘯䓠䓠䡤䓠䕄䓠䓠䑿䕌䓠䓠䣈䓠䓠䓠䓠䋪䒉䓠䓠䣅䓠䓠䓣䓠䍇䛐䜙䠗䢷䓠䓠䓱䓠䓲䟃䟱䙙䢻䓠䓠䓭䓠䎗䘯䜑䔫䡕䓠䓠䕓䓠䐯"
u"䘜䖰䙲䣈䓠䓠䓠䓠䒡䖸䓠䓠䢾䓠䓠䓪䓠䐶䜥䜲䌋䣈䓠䓠䓠䓠䑚䠬䓠䓠䣄䓠䓠䓤䓠䐼䝜䣆䔧䣆䓠䓠䓣䓠䍑䝞䎾䢝䣈䓠䓠䓠䓠䍟䗊䓠䓠䢷䓠䓱䓠䓠䎘䗶䓠䓠䢼䓠䓠䓬䓠䔏䐼䟃䝛䣆䓠䓠䓢䓠䓽䖤䣇䔐䣈䓠䓠䓠䓠䑆䚯䓠䓠䣆䓠䓠䓢䓠䗌䛲䠖䜚䞊䓠䓠䘞䓠䙬䗷䞇䙅䢸䓠䓠䓰䓠䔀䓙䠚䕃䣈䓠䓠䓠䓠䓎䔶䓠䓠䣈䓠䓠䓠䓠䘝䕿䓠䓠䣈䓠䓠䓠䓠䐋䛀䓠䓠䣆䓠䓠䓢䓠䔏䖀䢤䗪䣈䓠䓠䓠䓠䓴䘎䓠䓠䣈䓠䓠䓠䓠䓯䑯䓠䓠䣈䓠䓠䓠䓠䐑䞌䓠䓠䣈䓠䓠䓠䓠䒦䜈䓠䓠䣈䓠䓠䓠䓠䔕䝓䓠䓠䣈䓠䓠䓠䓠䖆䘋䓠䓠䣈䓠䓠䓠䓠䐕䞪䓠䓠䣈䓠䓠䓠䓠䒿䛙䓠䓠䢼䓠䓠䓬䓠䒥䖪䖪䓬䣇䓠䓠"
u"䓡䓠䓕䟯䙳䠡䣈䓠䓠䓠䓠䑐䟑䓠䓠䣈䓠䓠䓠䓠䒩䚱䓠䓠䣅䓠䓠䓣䓠䖅䡛䚬䠲䣈䓠䓠䓠䓠䓧䟭䓠䓠䣈䓠䓠䓠䓠䕕䛸䓠䓠䣇䓠䓠䓡䓠䕍䞰䙔䠼䢸䓠䓠䓰䓠䕨䙗䢙䘌䣈䓠䓠䓠䓠䖽䘶䓠䓠䣈䓠䓠䓠䓠䘝䞱䓠䓠䢘䓠䓧䔉䓠䐔䙦䞯䖜䢺䓠䓢䓫䓠䒪䙥䢋䑵䡕䓠䓠䕓䓠䗺䗤䞦䒺䞑䓠䕭䖊䓠䘟䓽䠯䑔䢬䓠䓠䓼䓠䔀䙹䜧䜦䠻䓠䓥䕧䓠䖎䕙䝕䔆䜃䓠䓠䚥䓠䚏䖼䝡䘄䡅䓠䓫䕘䓠䒐䙀䜼䘜䠹䓠䓠䕯䓠䖢䚦䠩䔢䢮䓠䓧䓳䓠䏍䛘䜠䛣䢑䓠䓦䔐䓠䖀䝯䝭䖥䢣䓠䓠䔅䓠䑀䚷䛄䜊䣈䓠䓠䓠䓠䎡䛡䓠䓠䢾䓠䓠䓪䓠䗅䚝䝰䜫䢲䓠䓠䓶䓠䏢䑷䠜䑱䠠䓠䓯䕹䓠䘝䔖䟠䗃䢾䓠䓪䓠䓠䐘䗷䓠䓠"
u"䡄䓠䕤䓠䓠䔄䖨䓠䓠䢗䓠䔑䓠䓠䓦䙎䓠䓠䣈䓠䓠䓠䓠䕽䒹䓠䓠䣂䓠䓦䓠䓠䔶䗚䓠䓠䣈䓠䓠䓠䓠䑨䘇䓠䓠䣈䓠䓠䓠䓠䑮䞌䓠䓠䣈䓠䓠䓠䓠䕳䜁䓠䓠䣈䓠䓠䓠䓠䚉䚣䓠䓠䔦䠼䔦䓠䓠䋠䕛䓠䓠䓯䢹䓠䓠䓠䈖䏊䓠䓠䘏䞕䓥䓠䓠䑼䕦䓠䓠䖧䟿䓠䓢䓠䍯䑺䢟䗻䘉䞟䓠䓠䓠䎙䚈䓠䓠䖆䠠䓡䓡䓠䍄䖠䜏䠝䙥䝀䓠䓤䓠䏎䘱䞀䝆䜕䚅䓪䓤䓠䒓䚋䟆䝵䠲䕰䓦䓠䓠䌀䖒䓠䓠䝻䘦䓧䓠䓠䑺䙠䓠䓠䠈䖗䓠䓪䓠䑧䛭䢢䏐䞘䘐䓠䓠䓠䏠䖔䓠䓠䚹䛬䓣䓠䓠䍬䕞䓠䓠䚔䗟䗱䔄䓠䔜䔌䡗䘜䚻䛂䓶䓶䓠䒯䗼䗸䢊䘦䚩䖎䔋䓠䖑䚔䡓䓔䞺䖐䔿䓠䓠䐣䝃䓠䓠䛶䘍䖄䓠䓠䔌䓨䓠䓠䗹䞥䓪䓠䓠䑎"
u"䘙䓠䓠䔰䠀䓠䕘䓠䞘䖼䡱䖗䗮䛎䓫䗁䓠䙗䓛䡮䓾䘰䝜䓼䓠䓠䕻䖅䓠䓠䠈䖜䓠䓤䓠䐮䖔䢻䐼䢛䔍䓠䓠䓠䏂䙦䓠䓠䠃䖠䓥䓠䓠䎕䙈䓠䓠䝍䙛䓠䓠䓠䐆䗹䓠䓠䜾䘏䔅䔗䓠䕯䚑䚩䟧䘫䝯䓧䓧䓠䖇䚲䣆䔧䚍䛔䔖䓲䓠䗴䗞䢲䖲䡐䔑䓠䔧䓠䕜䘿䠐䖄䠐䕺䓠䓿䓠䓩䙨䞶䜉䢊䔟䓠䓠䓠䑧䔷䓠䓠䝎䘒䔨䓠䓠䓖䗠䓠䓠䣈䓠䓠䓠䓠䉥䕗䓠䓠䢏䔐䓠䓩䓠䋼䛉䔏䣇䠰䕭䓠䓫䓠䎑䘁䠯䛳䣀䓨䓠䓠䓠䏁䞗䓠䓠䚷䛱䓠䓠䓠䎼䋗䓠䓠䟓䗕䓠䓠䓠䎘䗝䓠䓠䢸䓰䓠䓠䓠䌂䔥䓠䓠䣈䓠䓠䓠䓠䍃䙞䓠䓠䢹䓧䓠䓧䓠䌞䠑䛤䠹䢲䓰䓠䓦䓠䏙䙧䢣䏣䡮䔺䓠䓠䓠䐬䚻䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䠅䓠䖣"
u"䓠䓠䔽䕸䓠䓠䖨䓠䠀䓠䓠䓬䓗䓠䓠䛽䓠䚫䓠䓠䓷䓆䓠䓠䢽䓠䓫䓠䓠䐺䗁䓠䓠䞡䓠䘇䓠䓠䓾䓾䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䕖䕰䓠䓠䣅䓠䓣䓠䓠䒇䖏䓠䓠䣈䓠䓠䓠䓠䐟䝡䓠䓠䢟䓠䔉䓠䓠䓱䕢䓠䓠䡌䕕䓠䓧䓠䓵䘃䑟䄀䢷䓭䓠䓤䓠䓱䛅䝎䟯䢆䔙䓠䓩䓠䔇䙯䠻䛡䢡䓽䓥䓥䓠䔲䙸䟃䞁䣅䓢䓠䓢䓠䓖䜆䢘䎭䣈䓠䓠䓠䓠䓦䔿䓠䓠䢨䔀䓠䓠䓠䗃䙱䓠䓠䡂䕦䓠䓠䓠䓻䚪䓠䓠䢤䔄䓠䓠䓠䔒䙍䓠䓠䣈䓠䓠䓠䓠䔍䙹䓠䓠䟂䗠䓥䓠䓠䓊䖁䓠䓠䠌䖜䓠䓠䓠䓞䕗䓠䓠䡩䔸䓠䓧䓠䔮䘲䛭䠨䢺䓮䓠䓠䓠䓙䗌䓠䓠䢛䔊䓠䓣䓠䐣䛩䒿䣀䢩䓿䓠䓠䓠䓔䗻䓠䓠䣂䓥䓠䓢䓠䑴䛤䞛䈔"
u"䡇䕑䓫䓥䓠䕡䖽䛈䡉䣅䓠䓠䓣䓠䑄䑷䠥䜃䣅䓣䓠䓠䓠䐠䜕䓠䓠䣈䓠䓠䓠䓠䏢䖤䓠䓠䣈䓠䓠䓠䓠䒴䟔䓠䓠䣈䓠䓠䓠䓠䐛䛛䓠䓠䢼䓦䓠䓦䓠䐍䚿䡦䚏䣇䓡䓠䓠䓠䑕䡹䓠䓠䣅䓣䓠䓠䓠䍋䚋䓠䓠䢎䔚䓠䓠䓠䐭䗣䓠䓠䣆䓢䓠䓠䓠䎿䕹䓠䓠䢣䓥䓠䔀䓠䐉䖏䜺䛜䣈䓠䓠䓠䓠䌌䗵䓠䓠䣈䓠䓠䓠䓠䎔䜴䓠䓠䢾䓪䓠䓠䓠䐯䐇䓠䓠䣃䓣䓠䓣䓠䒰䚞䝖䟒䢙䓥䓥䔆䓠䓭䖿䟀䏅䚍䔶䚿䓧䓠䕁䕕䣈䓠䟵䖈䔊䓠䓠䑞䗦䓠䓠䢇䔐䓠䓱䓠䔐䝟䝋䙟䢾䓣䓠䓧䓠䓟䚢䠘䊩䡻䔩䓠䓤䓠䒥䙟䓹䣈䠆䖎䓠䓴䓠䓥䚊䜤䜫䜺䗄䓿䕪䓠䘸䕱䠥䓾䟇䔫䕿䓶䓠䖍䓕䣈䓩䙮䜺䓠䓠䓠䚡䔪䓠䓠䜴䘀䕓䓠䓠䖈"
u"䗓䓠䓠䝥䙃䓠䓠䓠䘄䛘䓠䓠䙞䝁䓠䓩䓠䖊䘙䣆䔕䜢䙏䓩䔎䓠䘄䚭䡜䖋䗞䛜䔵䕹䓠䜜䕼䢌䔑䢃䓠䔥䓠䓠䕋䕅䓠䓠䣃䓠䓥䓠䓠䓵䔃䓠䓠䣈䓠䓠䓠䓠䔒䙡䓠䓠䣈䓠䓠䓠䓠䓎䌡䓠䓠䣈䓠䓠䓠䓠䖚䒂䓠䓠䣈䓠䓠䓠䓠䓺䓧䓠䓠䣈䓠䓠䓠䓠䕉䗛䓠䓠䣈䓠䓠䓠䓠䒮䡒䓠䓠䣈䓠䓠䓠䓠䖚䜻䓠䓠䣇䓡䓠䓠䓠䔭䘇䓠䓠䣇䓠䓠䓡䓠䔟䔻䞓䞳䣈䓠䓠䓠䓠䒓䗾䓠䓠䣇䓡䓠䓠䓠䖺䘦䓠䓠䣈䓠䓠䓠䓠䚋䐪䓠䓠䣈䓠䓠䓠䓠䜃䖍䓠䓠䣈䓠䓠䓠䓠䓩䗰䓠䓠䣇䓡䓠䓠䓠䔂䝹䓠䓠䣈䓠䓠䓠䓠䙠䚵䓠䓠䣈䓠䓠䓠䓠䗵䟷䓠䓠䣈䓠䓠䓠䓠䕝䎥䓠䓠䣈䓠䓠䓠䓠䗆䙎䓠䓠䣈䓠䓠䓠䓠䕣䖹䓠䓠䣇䓡䓠"
u"䓠䓠䕴䜝䓠䓠䣇䓡䓠䓠䓠䖆䞦䓠䓠䣈䓠䓠䓠䓠䗄䡲䓠䓠䣈䓠䓠䓠䓠䗄䗽䓠䓠䣇䓡䓠䓠䓠䗞䝧䙭䡶䣈䓠䓠䓠䓠䑲䡋䓠䓠䣈䓠䓠䓠䓠䒶䜿䓠䓠䣈䓠䓠䓠䓠䒯䝰䓠䓠䣈䓠䓠䓠䓠䕋䡞䓠䓠䣈䓠䓠䓠䓠䙗䉛䓠䓠䣈䓠䓠䓠䓠䝂䓷䓠䓠䡍䕑䓠䓪䓠䘯䘜䟉䚕䢧䓠䓠䔁䓠䔹䓠䠟䜋䢿䓠䓠䓩䓠䔻䓠䞞䈛䡧䓦䓠䔼䓠䗠䔮䝲䖀䢸䓢䓠䓯䓠䔩䕑䝐䙊䣇䓡䓠䓠䓠䔛䑔䓠䓠䣄䓤䓠䓠䓠䔪䗘䓠䓠䢹䓠䓠䓯䓠䕔䒧䞆䞽䢼䓡䓠䓫䓠䕛䜃䝹䚃䢠䓡䓠䔇䓠䖈䞈䜧䞊䢶䓥䓠䓭䓠䖑䕃䞢䖟䣃䓢䓠䓣䓠䕺䛱䞠䘝䡙䕃䓠䓭䓠䖇䛡䞉䞜䢴䓮䓠䓧䓠䑘䞈䗡䢦䢺䓠䓠䓮䓠䖋䝗䝙䙦䡺䓰䓠䔟䓠䔶䙬䚷䟀"
u"䡠䓠䓠䕈䓠䝑䓜䠒䊣䢿䓠䓠䓩䓠䘫䚼䟤䝘䢛䓠䓠䔍䓠䢘䕘䠳䖸䙓䓠䓠䝕䓠䟟䖯䟬䗡䣈䓠䓠䓠䓠䔇䔫䓠䓠䣈䓠䓠䓠䓠䠟䔚䓠䓠䣈䓠䓠䓠䓠䓥䒼䓠䓠䢿䓠䓠䓩䓠䜓䛌䠵䔈䠶䓠䓠䕲䓠䜏䗆䟣䎑䣃䓠䓠䓥䓠䝚䘆䟺䊏䢩䓠䓠䓿䓠䝭䘸䟳䙯䣈䓠䓠䓠䓠䚘䘇䓠䓠䣈䓠䓠䓠䓠䟄䖁䓠䓠䣈䓠䓠䓠䓠䠞䙒䓠䓠䣈䓠䓠䓠䓠䡔䔃䓠䓠䢼䓬䓠䓠䓠䓑䞻䓠䓠䢻䓭䓠䓠䓠䔕䑂䓠䓠䣈䓠䓠䓠䓠䔼䖥䓠䓠䣈䓠䓠䓠䓠䔻䚐䓠䓠䣈䓠䓠䓠䓠䔟䑌䓠䓠䣈䓠䓠䓠䓠䝍䖉䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䝎䙰䓠䓠䣈䓠䓠䓠䓠䡛䗐䓠䓠䣈䓠䓠䓠䓠䟳䎳䓠䓠䣈䓠䓠䓠䓠䢡䑽䓠䓠䣈䓠䓠䓠䓠䓠"
u"䓠䓠䓠䣆䓠䓢䓠䓠䖔䜈䓠䓠䣈䓠䓠䓠䓠䟫䙂䓠䓠䡌䓫䕐䓠䓠䔞䔱䓠䓠䟔䔉䕚䔱䓠䔃䖰䞹䘱䗹䔘䔒䝅䓠䝽䒲䠛䓌䙈䗠䓱䙐䓠䞸䕁䠹䔞䢩䓶䓠䓩䓠䗎䖅䟵䔎䡑䔑䓠䔦䓠䙳䖩䝽䓒䙏䔲䗕䘒䓠䛐䖵䡆䗍䚠䓾䛔䓶䓠䕇䒩䞢䎕䢶䓲䓠䓠䓠䜦䖱䓠䓠䞖䔅䓠䗭䓠䞬䒹䢋䕵䚮䛺䓠䓠䓠䟇䕴䓠䓠䠐䕻䓽䓠䓠䛱䖦䓠䓠䢝䔋䓠䓠䓠䖧䗏䓠䓠䛃䓷䛎䓠䓠䖌䔸䓠䓠䛟䖵䗵䓠䓠䙽䕹䓠䓠䟸䓼䕽䓶䓠䘇䕐䡪䐉䢙䓬䓰䓳䓠䙠䗂䟙䗄䢺䓣䓠䓪䓠䕟䕐䞇䕘䣈䓠䓠䓠䓠䖴䖣䓠䓠䣂䓦䓠䓠䓠䖙䜫䓠䓠䢘䔐䓠䓠䓠䕞䙳䓠䓠䠹䓴䓠䕚䓠䘵䕙䝇䐐䢣䓥䓠䔀䓠䘫䚇䟟䎫䣁䓠䓠䓧䓠䗲䗵䛰䔲䢎䓨䓠"
u"䔒䓠䗖䜞䝳䟈䣈䓠䓠䓠䓠䗾䕃䓠䓠䢺䓠䓮䓠䓠䕛䔣䓠䓠䣈䓠䓠䓠䓠䗸䓺䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䛁䑃䓠䓠䣀䓠䓨䓠䓠䗋䙁䓠䓠䣈䓠䓠䓠䓠䙒䙨䓠䓠䣈䓠䓠䓠䓠䞪䘑䓠䓠䢧䓠䓪䓴䓢䌈䗚䜉䕪䢘䓠䓠䔎䓢䋡䙃䒧䛨䢴䓠䓠䓩䓫䋖䖵䖴䛼䡆䓠䓠䔭䔕䐵䖂䟊䑱䢷䓠䓠䓭䓣䏬䠝䘆䡀䢙䓠䓢䓵䓸䍩䛡䕆䜜䢤䓠䔄䓠䓠䒙䜲䓠䓠䢾䓠䓠䓠䓪䑤䜾䓠䓠䡰䓠䓡䔡䓶䐣䛙䙥䚎䠨䓠䔢䔳䓫䔫䘇䠏䔲䝻䓠䓧䖾䕈䖩䘎䞧䗆䜓䓠䓠䔶䙀䔊䕒䞓䗿䠣䓠䓧䓠䕾䑚䗔䓠䓠䢫䓠䓣䓠䓹䐦䛧䓠䓠䠍䓠䖈䓠䓳䔼䕸䓠䓠䢊䓠䔒䓠䓬䑉䕥䓠䓠䛋䓠䓲䚣䔈䝴䖘䡉䕜䟈䓠䓰䖰䔀䘻䘝䟇䖄"
u"䞵䓠䓨䗁䔊䙶䗰䠱䓡䟄䓠䓮䕀䕷䗑䖻䠑䕅䢦䓠䓣䓻䓣䕏䠁䛬䞇䢈䓠䓩䔃䓴䐔䕾䙌䘌䠳䓠䓢䔉䕋䕗䘾䟂䗣䠹䓠䓻䔸䓼䖍䚽䜒䚷䣈䓠䓠䓠䓠䓶䕯䓠䓠䠹䓠䕛䓠䓴䖰䗘䓠䓠䢙䓠䓠䓠䔏䓍䚐䓠䓠䢰䓠䓣䓠䓵䓍䗧䓠䓠䡗䓠䓣䓠䕎䗯䗋䓠䓠䡱䓠䔮䓠䓨䙗䗀䓠䓠䢝䓠䓠䓠䔋䛕䖎䓠䓠䣈䓠䓠䓠䓠䎴䖠䓠䓠䣈䓠䓠䓠䓠䐐䜰䓠䓠䡿䓠䓠䓢䔧䑱䚓䛣䟀䣈䓠䓠䓠䓠䐖䙣䓠䓠䢮䓠䓠䓩䓱䎪䔺䠇䊒䣈䓠䓠䓠䓠䍑䗗䓠䓠䣆䓠䓠䓢䓠䏫䝪䞑䞵䢬䓠䓠䓠䓼䑁䞝䓠䓠䢇䓠䓠䔡䓠䕝䙂䛩䟟䢴䓠䓠䓴䓠䔁䚆䛜䛋䣅䓠䓠䓣䓠䑐䛯䞩䞉䠜䓠䓠䓩䖃䓝䙅䝏䛰䢓䓠䓠䓣䔓䔲䞗䜴䚪䠃䓠䓠䓭䖘䓶"
u"䓿䝜䛈䝑䓠䓠䓧䙑䓹䖀䟲䔺䣁䓠䓠䓧䓠䋗䛭䚚䡡䢠䓠䓠䔈䓠䕄䞓䛕䝀䡂䓠䓠䕣䓣䔽䝈䝱䚮䢉䓠䓠䔜䓣䓆䝎䝖䜡䡖䓠䓠䕒䓠䐞䑋䟣䑹䢴䓠䓠䓴䓠䋵䒑䡞䘽䣂䓠䓠䓦䓠䔻䌯䟪䉬䣈䓠䓠䓠䓠䍽䚶䓠䓠䢸䓠䓠䓰䓠䖀䛣䟯䘹䢯䓠䓠䓦䓴䔃䝁䞫䝽䠮䓠䓠䓠䕺䑜䘑䓠䓠䠄䓠䓠䓾䖇䔼䘓䟠䘿䣈䓠䓠䓠䓠䓠䓠䓠䓠䣅䓠䓣䓠䓠䔗䗹䓠䓠䢴䓠䓴䓠䓠䘊䎥䓠䓠䣁䓠䓧䓠䓠䙀䙫䓠䓠䢒䓠䔖䓠䓠䕌䓰䓠䓠䡓䓠䕕䓠䓠䕠䕧䓠䓠䢽䓠䓫䓠䓠䘉䘘䓠䓠䢤䓠䔄䓠䓠䖀䖛䓠䓠䣈䓠䓠䓠䓠䘣䕘䓠䓠䢘䓠䔐䓠䓠䙼䔵䓠䓠䟎䓠䗚䓠䓠䕈䔰䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䞓䓠䘕䓠䓠䔿䔵䓠䓠䖪䓠䟾"
u"䓠䓠䓰䓠䓠䓠䛰䓠䚸䓠䓠䔓䓾䓠䓠䙗䓠䝑䓠䓠䔮䓷䓠䓠䝥䓠䙃䓠䓠䓣䓹䓠䓠䡆䓠䕢䓠䓠䔘䕢䓠䓠䢴䓠䓴䓠䓠䓭䕙䓠䓠䣈䓠䓠䓠䓠䘬䚹䓠䓠䣈䓠䓠䓠䓠䓴䙊䓠䓠䢽䓠䓫䓠䓠䋽䖨䓠䓠䢯䓠䓹䓠䓠䔢䖁䓠䓠䡫䓠䔽䓠䓠䗎䘥䓠䓠䢿䓠䓠䓩䓠䓨䚬䢂䎮䡫䓠䓠䔽䓠䑌䗪䗟䗡䣀䓠䓠䓨䓠䎭䔀䞵䈯䢋䓠䓠䔝䓠䏹䘹䗋䝘䢱䓠䓠䓷䓠䎕䔆䛪䔡䣀䓠䓠䓨䓠䓾䜲䣇䓗䣈䓠䓠䓠䓠䒒䒷䓠䓠䣈䓠䓠䓠䓠䑡䋬䓠䓠䣈䓠䓠䓠䓠䎏䖖䓠䓠䣆䓠䓠䓢䓠䒋䓔䛗䡀䣈䓠䓠䓠䓠䐲䜰䓠䓠䣈䓠䓠䓠䓠䐝䕦䓠䓠䣈䓠䓠䓠䓠䕶䘀䓠䓠䣇䓠䓠䓡䓠䓋䕚䞦䈠䢾䓠䓪䓠䓠䑏䖍䓠䓠䣅䓠䓠䓣䓠䗐䘜䣅䔫"
u"䢟䓠䓠䔉䓠䓞䕙䛹䠓䣈䓠䓠䓠䓠䗋䗤䓠䓠䢾䓠䓠䓪䓠䙮䔝䟝䛦䣈䓠䓠䓠䓠䒹䜗䓠䓠䣈䓠䓠䓠䓠䐾䖳䓠䓠䣈䓠䓠䓠䓠䏿䚽䓠䓠䣈䓠䓠䓠䓠䑳䟘䓠䓠䣈䓠䓠䓠䓠䗀䡑䓠䓠䣈䓠䓠䓠䓠䓰䟤䓠䓠䣇䓠䓠䓡䓠䓳䝡䕾䢵䢴䓠䓠䓴䓠䖍䝡䜚䠒䣅䓠䓠䓣䓠䓶䙠䖲䢲䣈䓠䓠䓠䓠䓞䙯䓠䓠䣈䓠䓠䓠䓠䓭䝷䓠䓠䣈䓠䓠䓠䓠䔫䗮䓠䓠䣄䓠䓠䓤䓠䖱䜌䣃䑸䢹䓠䓠䓯䓠䗏䖰䠜䘠䠾䓠䓠䓤䕦䕁䜂䠔䕪䝣䓠䓠䓡䙄䓛䕵䞝䞩䠅䓠䓠䓧䖛䔔䗑䝠䛦䡥䓠䓠䓢䕂䔍䜋䝔䝞䠬䓠䓠䓧䕵䔟䙞䝣䙟䟈䓠䓠䓤䗜䓭䘥䝉䘆䜏䓠䓠䓡䚘䔑䖡䞡䞢䞬䓠䓠䓨䗳䔬䘑䞯䙼䜝䓠䓠䓷䙵䓕䔨䠠䏬䢇䓠䓠䓥䔜䖸"
u"䘶䜰䠄䝫䓠䓠䓣䘺䔠䘬䜯䘇䗁䓠䓠䓠䟧䓴䓆䓠䓠䠩䓠䓠䓸䕦䖍䘠䟽䏀䚱䓠䓠䓫䛬䔆䕔䝕䟋䡮䓠䓠䔹䓡䐷䚒䖜䝕䢏䓠䓠䓶䔂䔹䙻䜷䝐䢾䓠䓪䓠䓠䓓䒽䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䖩䕮䓠䓠䢺䓠䓮䓠䓠䕁䔧䓠䓠䣈䓠䓠䓠䓠䛣䛦䓠䓠䣈䓠䓠䓠䓠䘘䜹䓠䓠䣈䓠䓠䓠䓠䕲䙋䓠䓠䡚䓠䓠䕎䓠䗰䏸䜃䉌䢝䓠䓠䔋䓠䖈䐈䜼䖭䣃䓠䓠䓥䓠䕿䑟䞠䈩䢬䓠䓧䓵䓠䖍䖳䟕䜶䣅䓠䓠䓣䓠䕖䗿䙖䅂䡱䓠䓠䔷䓠䗹䗚䠐䖶䢩䓠䓠䓿䓠䙷䙈䟕䛂䢾䓠䓠䓪䓠䕻䓔䠧䒨䣅䓠䓠䓣䓠䔬䛼䝥䖒䢬䓠䓠䓼䓠䓼䙍䞂䞓䣈䓠䓠䓠䓠䕦䟿䓠䓠䢺䓠䓠䓮䓠䕪䡊䠨䙈䣈䓠䓠䓠䓠䖀䝂䓠䓠䣇䓠䓠"
u"䓡䓠䚜䜘䡓䚶䡨䓠䔨䓸䓠䔎䙵䢄䎃䡡䓠䓠䕇䓠䏝䚣䕅䛇䢩䓠䓠䓿䓠䑯䛛䛕䕮䣄䓠䓠䓤䓠䏑䜹䖝䢶䡬䓠䓠䔼䓠䕝䘹䡶䔥䢲䓠䓠䓶䓠䏚䙺䘯䟳䣈䓠䓠䓠䓠䌠䘴䓠䓠䢕䓠䓠䔓䓠䒌䙃䟪䘞䡤䓠䓠䕄䓠䑌䗒䖯䘤䢨䓠䓦䓺䓠䏙䝣䖘䠣䣇䓠䓠䓡䓠䎜䟁䔫䣅䢾䓠䓠䓪䓠䌪䛫䕗䜵䣈䓠䓠䓠䓠䋦䚃䓠䓠䣈䓠䓠䓠䓠䊞䔒䓠䓠䠧䓠䓠䖁䓠䗥䘲䠁䜗䣀䓠䓠䓨䓠䒆䕘䟏䜊䣈䓠䓠䓠䓠䓮䑻䓠䓠䣈䓠䓠䓠䓠䓍䚞䓠䓠䢈䓠䓠䔠䓠䔹䕭䜷䕷䣈䓠䓠䓠䓠䑄䘆䓠䓠䣅䓠䓠䓣䓠䏨䓂䝥䟜䢿䓠䓠䓩䓠䓍䖛䛰䘯䣈䓠䓠䓠䓠䕛䔈䓠䓠䣅䓠䓠䓣䓠䐊䜨䙤䠂䢴䓠䓠䓴䓠䑭䚨䡇䖴䣈䓠䓠䓠䓠䒼䜀䓠䓠"
u"䣇䓠䓠䓡䓠䖾䜮䠖䜚䠪䓠䓠䕾䓠䔸䔺䛁䖔䣈䓠䓠䓠䓠䓒䘅䓠䓠䣈䓠䓠䓠䓠䍥䖐䓠䓠䢱䓠䓠䓷䓠䕣䛍䙘䜯䣇䓠䓠䓡䓠䐎䜸䟈䝼䣈䓠䓠䓠䓠䑲䠇䓠䓠䣈䓠䓠䓠䓠䑪䝁䓠䓠䣈䓠䓠䓠䓠䏃䙗䓠䓠䣆䓠䓠䓢䓠䓕䠂䛺䝠䣈䓠䓠䓠䓠䕺䞱䓠䓠䣈䓠䓠䓠䓠䏜䘉䓠䓠䣈䓠䓠䓠䓠䓥䞒䓠䓠䡒䓠䓭䕉䓠䓺䛭䜜䝔䢫䓠䓤䓹䓠䑬䚒䛟䗂䣈䓠䓠䓠䓠䎱䙊䓠䓠䠡䓠䔰䔶䓠䔉䓔䟭䔟䠁䓠䓮䖚䓠䘁䗭䠦䓬䡝䓠䔁䔪䓠䑧䕳䜪䓗䢨䓠䓠䔀䓠䗦䕵䟷䖰䛠䓠䓠䛈䓠䚦䖗䝫䘣䠒䓠䓨䖎䓠䖿䘐䝞䗪䡓䓠䔊䔫䓠䑯䘶䟘䒓䢘䓠䓠䔐䓠䑫䗢䚵䙲䢉䓠䓫䔕䓠䑊䜮䚛䞻䣂䓠䓠䓦䓠䓍䛄䢕䓻䢶䓠䓠䓲䓠䒉"
u"䑭䡛䙘䢠䓠䓠䔈䓠䕠䚽䞽䗽䢯䓠䓹䓠䓠䐻䙨䓠䓠䣈䓠䓠䓠䓠䏦䕿䓠䓠䣈䓠䓠䓠䓠䏽䜨䓠䓠䣈䓠䓠䓠䓠䗔䕂䓠䓠䣈䓠䓠䓠䓠䕌䜲䓠䓠䣈䓠䓠䓠䓠䘿䜃䓠䓠䢄䓠䔤䓠䓠䕡䚜䓠䓠䛵䓠䓠䚳䓠䘞䗚䚗䘹䠹䓠䓠䕯䓠䗌䖃䟤䗄䢬䓠䓠䓼䓠䔔䔑䟢䗵䢍䓠䓠䔛䓠䕟䓠䞻䑌䢷䓠䓠䓱䓠䔆䔀䞔䙦䣈䓠䓠䓠䓠䓭䓡䓠䓠䣈䓠䓠䓠䓠䔛䓡䓠䓠䣈䓠䓠䓠䓠䖱䕁䓠䓠䣈䓠䓠䓠䓠䓬䓮䓠䓠䣈䓠䓠䓠䓠䓣䒏䓠䓠䢽䓠䓫䓠䓠䕟䕟䓠䓠䢿䓠䓠䓩䓠䔄䓣䟇䙖䢋䓠䓪䔓䓠䕥䓌䝯䜰䢥䓠䓰䓳䓠䔠䔌䝨䜻䢾䓠䓠䓩䓠䓧䓱䛘䘊䣆䓠䓠䓢䓠䓕䓳䛗䙯䡾䓠䓱䔙䓠䖨䔐䟒䖠䣈䓠䓠䓠䓠䓦䔜䓠䓠䢾䓠䓪"
u"䓠䓠䓎䒹䓠䓠䠄䓠䔵䕏䓠䖳䓦䢌䔊䝸䓠䘰䓠䓠䒚䔡䓠䓠䣃䓠䓥䓠䓠䕧䙗䓠䓠䢿䓠䓠䓩䓠䔂䔁䛞䠷䣇䓠䓠䓡䓠䓹䔛䚼䡏䣈䓠䓠䓠䓠䓾䐽䓠䓠䣈䓠䓠䓠䓠䓬䓡䓠䓠䢫䓠䓠䓽䓠䔴䒐䝉䘯䣈䓠䓠䓠䓠䓿䓁䓠䓠䣈䓠䓠䓠䓠䔣䔛䓠䓠䣆䓠䓠䓢䓠䑷䓤䝌䒢䢹䓠䓠䓯䓠䎼䔬䘉䠴䣈䓠䓠䓠䓠䓝䓤䓠䓠䣇䓠䓠䓡䓠䒚䓐䗜䇪䣇䓠䓠䓡䓠䓤䒨䚳䡓䣈䓠䓠䓠䓠䓣䓫䙽䚱䣈䓠䓠䓠䓠䙉䘅䓠䓠䣈䓠䓠䓠䓠䓠䓠䓠䓠䣈䓠䓠䓠䓠䔢䗋䓠䓠䣈䓠䓠䓠䓠䓹䒫䓠䓠䢽䓠䓠䓫䓠䓄䓓䢶䐤䢢䓠䓠䔆䓠䓾䑖䜸䓗䡿䓠䓠䔩䓠䖋䔙䟂䘨䢸䓠䓤䓬䓠䔖䔃䜶䝧䢻䓠䓠䓭䓠䔄䓰䝌䖂䣈䓠䓠䓠䓠䓢䓫䓠䓠"
u"䣈䓠䓠䓠䓠䔔䓧䓠䓠䢯䓠䓠䓹䓠䔋䓕䝅䑄䣁䓠䓠䓧䓠䓵䓨䜛䘀䣈䓠䓠䓠䓠䓧䓢䓠䓠䢵䓠䓠䓳䓠䔆䓉䞉䔴䣈䓠䓠䓠䓠䔪䕱䓠䓠䣈䓠䓠䓠䓠䓯䓇䓠䓠䣈䓠䓠䓠䓠䒾䓯䓠䓠䣈䓠䓠䓠䓠䔦䖚䓠䓠";
	static constexpr int policyRoots[]={0,1005,1934,};
	struct ReplyEstimate {double p[5]{};V move,dash;};
	ReplyEstimate estimateReply(const Player &p,const Dart &d,const Player &seen,const Dart &inc,int h)const{
		V here=pos(p),delta=pos(seen)-here,axis=delta.unit(),side=axis.side();
		double sign=vel(p).dot(side);if(std::abs(sign)<30)sign=(home-here).dot(side);
		if(sign<0)side=side*(-1);
		double x[36];int count=0;
		auto add=[&](double a){x[count++]=a;};
		auto vector=[&](V v){add(v.dot(axis));add(v.dot(side));};
		add(delta.len());add(p.st);add(p.timer);add(p.cd);add(d.st);add(inc.st);add(seen.st);add(seen.timer);add(seen.cd);add(seen.expose);
		vector(vel(p));vector(vel(seen));vector({double(p.ax),double(p.ay)});vector({double(seen.ax),double(seen.ay)});
		vector(d.st!=D_HAND?pos(d)-here:V{});vector(inc.st!=D_HAND?pos(inc)-here:V{});
		vector(inc.st!=D_HAND?vel(inc):V{});vector(home-here);add(d.left);add(inc.left);
		add(d.st!=D_HAND?(pos(d)-here).len():0);add((delta+vel(seen)*6).len());
		for(V a:{axis,axis*(-1),side,side*(-1),(axis+side)*.707,(axis-side)*.707}){
			int mask=0,bit=1;
			for(int len:{650,1500,3000}){int c=cell(here+a*len,h+4);if(c!=C_PIT && c!=C_WALL)mask|=bit;bit*=2;}
			add(mask);
		}
		ReplyEstimate estimate;
		for(int j:policyRoots){
			while(policyTree[j].f>=0){const auto &node=policyTree[j];j=x[node.f]<=node.cut?node.l:node.r;}
			const auto &leaf=policyLeaf[policyTree[j].l];
			for(int i=0;i<5;i++)estimate.p[i]+=leaf[i]/3000.;
			estimate.move=estimate.move+(axis*leaf[5]+side*leaf[6])*(1./3000.);
			estimate.dash=estimate.dash+(axis*leaf[7]+side*leaf[8])*(1./3000.);
		}
		return estimate;
	}
	Action simulatedReply(const Game &g,int k,int h,const Player &seen,const Dart &seenD,int mode)const{
		auto &p=g.p[k];const auto &d=g.d[k];
		if(p.st!=S_FREE && p.st!=S_DASH && p.st!=S_RECALL)return {};
		V src=pos(p),line=pos(seen)-src;double dist=line.len();
		auto estimate=estimateReply(p,d,seen,seenD,h);
		V move=estimate.move;
		if(move.len()>.30)move=move.unit();else move={};
		if(cell(src+move*cf.run_v,h)==C_PIT)move={};
		bool slash=p.st==S_FREE || p.st==S_RECALL || g.dash_moving(p);
		bool free=p.st==S_FREE || p.st==S_RECALL;
		double lead=clip(3.+dist/1000.,3.,9.);
		V aim=pos(seen)+vel(seen)*lead-src;
		if(seen.st==S_DASH)aim=line+V{double(seen.ax),double(seen.ay)}*(.001*cf.dash_v*clip(seen.timer-cf.dash_post,0,cf.dash_t));
		double rate=mode==0?.55:mode==2?1.:1.6;
		if(slash && estimate.p[A_MELEE]>.13*rate){
			V melee=seen.st==S_DASH?aim:line+vel(seen)*4;
			return command({},A_MELEE,melee.unit());
		}
		if(free && d.st==D_HAND && estimate.p[A_THROW]>.13*rate && los(src,pos(seen)))
			return command(move,A_THROW,aim.unit());
		if(free && !p.cd && estimate.p[A_DASH]>.075*rate){
			V dir=estimate.dash.len()>.28?estimate.dash.unit():line.unit();
			if(cell(src+dir*(cf.dash_v*cf.dash_t),h+6)!=C_PIT) return command({},A_DASH,dir);
		}
		if(free && d.st==D_GROUND && estimate.p[A_RECALL]>.14*rate)return command({},A_RECALL);
		if(p.st==S_RECALL && move.len()<.7)return {};
		return command(move);
	}
	struct Choice {
		Plan plan;
		V turn;
	};
	// Eight walk headings, stand, eight dashes, four throwing movement
	// sectors, melee and recall. Store the preferred follow-up turn as well.
	static constexpr int candidateCount=23;
	Choice candidates[candidateCount];
	// A small set of different first actions survives the geometric search.
	// Play each from identical hypotheses about the four unseen frames.
	Plan playOut(const Obs &o,Plan fallback,double importance){
		if(n>4 || target<0 || (actor[target].oldpos-me).len()>7500 ||
		   (actor[target].hidden && grass[target].span>2100))return fallback;
		int delay=std::min<int>(t,cf.delay);
		constexpr int steps=11, policies=5;
		double value[candidateCount]{},totalWeight=0;
		auto &behavior=response[target];
		ratePolicies(o,target,t-delay);
		const int category=o.d[target].st==D_HAND;
		behavior.frame=o.p[target].vis && delay>0?t-delay+1:-1;
		behavior.category=category;
		for(int mode=0;mode<policies;mode++){
			Game start(info(),o);start.t=t-delay;
			for(int k=0;k<n;k++)if(k!=s && actor[k].valid && !o.p[k].vis){
				auto &p=start.p[k];p=memory[k];p.unknown=0;p.alive=1;p.team=info().team[k];
				V guess=grass[k].point[mode%3];p.x=std::lround(guess.x);p.y=std::lround(guess.y);
				p.vx=p.vy=0;p.st=S_FREE;p.timer=0;
			}
			auto enemyAction=[&](Game &g,int k,int h,const Player &seen,const Dart &seenD){
				const Player &p=g.p[k];V here=pos(p),delta=pos(seen)-here;double dist=delta.len();
				V axis=delta.unit(),movement=actor[k].oldvel*(1./cf.run_v);
				bool has=g.d[k].st==D_HAND;
				bool hidden=cell(pos(seen),h-cf.delay)==C_GRASS && !seen.expose && !dart_flying(seenD.st) && seenD.st!=D_RISE && dist>cf.see_r;
				double lead=mode==0?0:mode==1?cf.delay+3.:mode==2?cf.delay+dist/cf.dart_v:mode==3?3.:9.;
				V aim=(delta+vel(seen)*lead).unit();
				if(mode==1 || mode==4)movement=(g.d[k].st==D_GROUND)?(pos(g.d[k])-here).unit():axis;
				if(mode==2 || mode==3)movement=(axis.side()*(mode==2?1:-1)+movement*.55-axis*.25).unit();
				if(cell(here+movement*cf.run_v,h)==C_PIT)movement={};
				Action a=command(movement);
				if(hidden)return a;
				if(n==2 && !actor[k].hidden && (mode==2 || mode==4))
					return simulatedReply(g,k,h,seen,seenD,mode);
				bool locked=seen.st==S_STUN || seen.st==S_SLASHED || seen.st==S_KICKED;
				V q=delta+vel(seen)*(locked?2.:cf.delay+1.);
				if((p.st==S_FREE || g.dash_moving(p)) && q.len()<cf.slash_reach+100 && los(here,pos(seen)))return command({},A_MELEE,q.unit());
				if(p.st!=S_FREE)return a;
				if(has && (mode==3 || mode==1) && (seen.st==S_THROW || seenD.st==D_OUT)){
					V ray=seen.st==S_THROW?V{double(seen.ax),double(seen.ay)}.unit():vel(seenD).unit();
					V src=seen.st==S_THROW?pos(seen):pos(seenD);
					double arrival=(here-src).dot(ray)-cf.dart_v*(cf.delay+(seen.st==S_THROW?-seen.timer:0));
					if(arrival>300 && arrival<cf.slash_reach+cf.dart_v && std::abs((here-src).dot(ray.side()))<radius)
						return command({},A_MELEE,ray*(-1));
				}
				bool chase=(!has || (mode==1 && seenD.st!=D_HAND));
				if(chase && (mode==1 || mode==4) && !p.cd && q.len()>1900 && q.len()<4700 && cell(here+q.unit()*(cf.dash_v*cf.dash_t),h+6)!=C_PIT)
					return command({},A_DASH,q.unit());
				if(has && dist<(locked?6200:mode==1?3000:mode==3?3800:mode==4?4350:5200) && los(here,pos(seen)))
					return command(movement,A_THROW,aim);
				return a;
			};
			bool consistent=true;
			auto otherTarget=[&](Game &g,int k,int h,const Player &us,const Dart &ourD){
				if(aliveEnemies==1)return enemyAction(g,k,h,us,ourD);
				const Player *focus=&us;const Dart *d=&ourD;
				V base=pos(g.p[k]);
				double nearest=(pos(us)-base).len()-(preferredEnemy[k]==s?850:0);
				if(cell(pos(us),h-delay)==C_GRASS && !us.expose && nearest>cf.see_r && ourD.st==D_HAND)nearest+=4200;
				Player alt;Dart altD;
				for(int who=0;who<n;who++)if(who!=k && who!=s && g.p[who].alive && info().team[k]!=info().team[who]){
					const auto &e=actor[who];V q=e.path[0][std::max(0,h-delay)];
					if(h<delay)q=e.oldpos+(q-e.oldpos)*clip((h+delay)*.10,0,1);
					double dist=(q-base).len();
					if(e.hidden && dist>cf.see_r)dist+=4200;
					if(preferredEnemy[k]==who)dist-=850;
					if(dist<nearest){nearest=dist;alt=memory[who];alt.x=std::lround(q.x);alt.y=std::lround(q.y);
						altD=o.d[who];focus=&alt;d=&altD;}
				}
				return enemyAction(g,k,h,*focus,*d);
			};
			for(int h=-delay;h<0;h++){
				start.p[s]=history[(t+h)%HISTORY];start.p[s].team=info().team[s];
				start.d[s]=histD[(t+h)%HISTORY];Action a[MAXP]{};a[s]=histA[(t+h)%HISTORY];
				int ix=std::max<int>(0,t+h-delay)%HISTORY;
				for(int k=0;k<n;k++)if(k!=s && start.p[k].alive)a[k]=otherTarget(start,k,h,history[ix],histD[ix]);
				start.over=false;start.step(a);restoreContact(start,t+h+1);
				if(h==-delay)behavior.next[mode]=start.p[target];
				const Player &real=history[(t+h+1)%HISTORY];
				if(!start.p[s].alive || (start.p[s].st==S_STUN)!=(real.st==S_STUN))consistent=false;
			}
			double weight=(consistent?1.:.13)*std::exp(5.0*behavior.skill[category][mode]);if(n==2 && (mode==2 || mode==4))weight*=1.7;totalWeight+=weight;
			start.p[s]=o.me();start.p[s].team=info().team[s];start.d[s]=o.my_dart();
			for(int k=0;k<n;k++)if(k!=s && o.p[k].alive)start.p[k].alive=1;
			double initialBalance=weaponBalance(start);
			for(int j=0;j<candidateCount;j++){
				const Choice &c=candidates[j];
				if(c.plan.score<fallback.score-85)continue;
				Game g=start;
				Player future[steps],foe[steps];Dart weapon[steps];
				double result=0;
				for(int h=0;h<steps && g.p[s].alive;h++){
					future[h]=g.p[s];foe[h]=g.p[target];weapon[h]=g.d[s];
					int ix=std::max<int>(0,t+h-delay)%HISTORY;
					const auto &seen=h>=delay?future[h-delay]:history[ix];
					const auto &seenD=h>=delay?weapon[h-delay]:histD[ix];
					Action a[MAXP]{};
					a[s]=h==0?c.plan.a:command(h>=4?c.turn:V{c.plan.a.mx*.001,c.plan.a.my*.001});
					if(g.p[s].st==S_RECALL && h>0)a[s]={};
					for(int k=0;k<n;k++)if(k!=s && g.p[k].alive)a[k]=otherTarget(g,k,h,seen,seenD);
					if(h>0 && (g.p[s].st==S_FREE || g.dash_moving(g.p[s]))){
						const auto &e=actor[target];V delta=e.path[0][std::min(H,h+2)]-pos(g.p[s]);
						bool immune=e.state==S_STUN && e.freeAfter>=h+2;
						if(h>=delay && !e.hidden){
							const auto &latest=foe[h-delay];
							V observed=pos(latest)+vel(latest)*(latest.st==S_STUN?2.8:cf.delay+1.);
							if(latest.st==S_DASH)observed=pos(latest)+V{latest.ax*.001,latest.ay*.001}*
								(cf.dash_v*clip(latest.timer-cf.dash_post,0,cf.dash_t));
							delta=observed-pos(g.p[s]);immune=latest.st==S_STUN && latest.timer>=cf.delay+2;
						}
						if(delta.len()<reach-100 && (g.d[s].st==D_HAND || !immune) && los(pos(g.p[s]),pos(g.p[s])+delta))a[s]=command({},A_MELEE,delta.unit());
						else if(g.p[s].st==S_FREE && g.d[s].st==D_HAND && h>2 && delta.len()<2950 && !e.hidden)
							a[s]=command(V{a[s].mx*.001,a[s].my*.001},A_THROW,delta.unit());
					}
					bool wasStunned=g.p[s].st==S_STUN;int kills=g.p[s].kills;
					g.over=false;g.step(a);
					double decay=1.-.035*h;
					result+=(g.p[s].kills-kills)*decay*(aliveEnemies==1?90.:52.);
					if(!g.p[s].alive){result-=(aliveEnemies==1?102.:135.)*decay;break;}
					if(!wasStunned && g.p[s].st==S_STUN)result-=26*decay;
					for(int k=0;k<n;k++)if(g.p[k].alive && g.p[k].st==S_STUN && g.p[k].timer==cf.kick_stun){
						const Player &victim=g.p[k];V landing=stunEnd(victim);
						if(cell(landing,h+victim.timer)==C_PIT)result+=(k==s?-100.:k==target?85.:0.)*decay*1.32;
						else if(k==target && (g.d[s].st==D_HAND ||
								(g.d[s].st==D_GROUND && (pos(g.d[s])-pos(g.p[s])).len()<2450)))
							result+=30*decay*1.32;
					}
					if(!g.p[target].alive && aliveEnemies==1)break;
				}
				if(g.p[s].alive && g.p[target].alive)result+=48*(weaponBalance(g)-initialBalance);
				value[j]+=weight*result;
			}
		}
		Plan best;
		for(int j=0;j<candidateCount;j++){
			Plan p=candidates[j].plan;
			if(p.score<fallback.score-85)continue;
			p.score+=value[j]*importance/totalWeight;
			if(p.score>best.score)best=p;
		}
		return best;
	}
	double blade(V p,int h,V &aim,bool kick=false) const{
		struct Hit {V dir; double w; int k;bool close;};
		Hit hits[MAXP*NMODEL];int count=0;
		for(int k=0;k<n;k++)if(actor[k].valid){
			const auto &e=actor[k];

			for(int m=0;m<NMODEL;m++){
				V q=e.path[m][h],d=q-p;double l=d.len(),bladeReach=kick?cf.kick_reach:cf.slash_reach;
				if(l<bladeReach+350 && los(p,q)){
					double f=e.weight[m]*clip((bladeReach+270-l)/470,0,1);
					if(kick){
						if(e.state==S_STUN && memory[k].timer>=h+cf.delay)continue;
						V v=d.unit()*cf.kick_v;Body victim{std::lround(q.x),std::lround(q.y),std::lround(v.x),std::lround(v.y)};
						for(int z=0;z<cf.kick_stun;z++){
							move_body(live,cf.body_r,victim.x,victim.y,victim.vx,victim.vy);
							victim.vx=rdiv(victim.vx*cf.kick_keep,1000);victim.vy=rdiv(victim.vy*cf.kick_keep,1000);
						}
						if(cell(pos(victim),h+cf.kick_stun)==C_PIT)f*=2.6;
					}
					if(f>0)hits[count++]={d.unit(),e.hidden?f*.36:f,k,l<=cf.body_r};
				}
			}
		}
		double best=0;
		auto test=[&](V dir){
			double scores[MAXP]={};
			for(int i=0;i<count;i++){
				const auto &x=hits[i];double cos=dir.dot(x.dir);
				double covered=x.close?1.:clip((cos-(.001*(kick?cf.kick_cos:cf.slash_cos)-.09))/.15,0,1);
				scores[x.k]+=x.w*covered;
			}
			double top=0,total=0,friendRisk=0;
			for(int k=0;k<n;k++){
				if(actor[k].enemy){top=std::max(top,scores[k]);total+=scores[k];}
				else friendRisk+=scores[k];
			}
			double val=top+.48*(total-top)-1.5*friendRisk;
			if(val>best){best=val;aim=dir;}
		};
		for(int i=0;i<count;i++)if(actor[hits[i].k].enemy){
			test(hits[i].dir);
			if(count>1)test((hits[i].dir+hits[(i+1)%count].dir).unit());
		}
		return best;
	}
	bool clipClash(V a,V &b,int h) const{
		if(!cf.clash)return false;
		double best=2,rr=2*cf.dart_r;
		for(const auto &f:flights[h])if(f.model==0){
			V delta=a-f.a,v=(b-a)-(f.b-f.a);double vv=v.dot(v);
			if(delta.dot(delta)<=rr*rr || vv<=0)continue;
			double z=clip(-delta.dot(v)/vv,0.,1.);
			V d=delta+v*z;
			if(d.dot(d)<=rr*rr)best=std::min(best,z);
		}
		if(best>1)return false;
		b=a+(b-a)*best;return true;
	}
	// Score a ray by swept relative motion over multiple opponent policies.
	// A late intercept is easier to dodge or parry once the throw is visible.
	std::pair<double,V> aimThrow(const Obs &o,V origin){
		double best=0;V aim{};shotTarget=-1;
		if(o.my_dart().st!=D_HAND || o.me().st!=S_FREE || cf.throw_pre>=H)return {best,aim};
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
			const auto &e=actor[k];double d=(e.path[0][0]-origin).len();
			if(d>cf.range+1300 || (e.hidden && grass[k].span>1700 && t-cf.delay-lastSeen[k]>10))continue;
			int impact=cf.throw_pre; double len=0;
			while(impact<H && len<d-radius*.30){
				len+=std::max<double>(cf.dart_vmin,cf.dart_v-(impact-cf.throw_pre)*cf.dart_dec);impact++;
			}
			V start=(e.path[0][impact]-origin).unit();
			V center=(e.oldpos-origin).unit();
			for(int j=-12;j<=12+NMODEL;j++){
				double angle=.065*j;
				V ray=center*std::cos(angle)+center.side()*std::sin(angle);
				if(j==-12)ray=start;
				if(j>12)ray=(e.path[j-13][impact]-origin).unit();
				if((origin-e.oldpos).dot(ray)>0)continue;
				double modelHit[NMODEL]={};double early[NMODEL]={};bool defendable[NMODEL]{};
				V a=origin;double rem=cf.range;
				for(int h=cf.throw_pre+1;h<=H && rem>0;h++){
					double dl=std::min<double>(rem,std::max<double>(cf.dart_vmin,cf.dart_v-(h-cf.throw_pre-1)*cf.dart_dec));
					rem-=dl;V b=a+ray*dl;
					i64 hx,hy;bool wall=seg_wall(live,std::lround(a.x),std::lround(a.y),std::lround(b.x),std::lround(b.y),hx,hy);
					if(wall)b={double(hx),double(hy)};
					bool clash=clipClash(a,b,h);
					for(int m=0;m<NMODEL;m++){
						double miss=swept(a-e.path[m][h-1],b-e.path[m][h]);
						int start=h-cf.slash_pre;
						if(cf.block && start>=cf.delay+1 && start>=e.freeAfter && e.modelHand[m<(n>4?3:10)?m:0][start] &&
						   (a-e.path[m][h]).len()<cf.slash_reach-80)defendable[m]=true;
						double reaction=clip(1.-(e.weapon[h]?.145:.125)*std::max(0.,h-std::max<double>(cf.delay+2,e.freeAfter+1)),.13,1);
						double hit=clip((radius+240-miss)/520,0,1)*reaction;
						if(defendable[m])hit*=0.23;
						modelHit[m]=std::max(modelHit[m],hit);
						if(h<=std::max<i64>(cf.delay+2,e.freeAfter+1))early[m]=std::max(early[m],hit);
					}
					a=b;if(wall||clash)break;
				}
				double q=0,fast=0;
				for(int m=0;m<NMODEL;m++){
					q+=e.weight[m]*modelHit[m];
					fast+=e.weight[m]*early[m];
				}
				if(e.hidden)q*=grass[k].span<1700?.89:.6;
				if(n>4)for(int u=0;u<n;u++)if(actor[u].valid&&!actor[u].enemy){
					V r=actor[u].path[0][impact]-origin;
					if(r.dot(ray)>0 && r.dot(ray)<cf.range && std::abs(r.dot(ray.side()))<radius+300)q-=1;
				}
				bool distracted=false;
				if(aliveEnemies>1)for(int u=0;u<n;u++)if(u!=k && actor[u].valid && info().team[k]!=info().team[u] && (actor[u].path[0][0]-e.path[0][0]).len()<d-1700)distracted=true;
				bool locked=(e.state==S_DASH && e.freeAfter>=1) || e.freeAfter>=2;
				bool blind=ambush && d>cf.see_r+500;
				bool ranged=farShot[k]>4550 && enemyShotCount[k]>=1;
				int victimTile=index(e.oldpos),ourTile=index(me);
				bool territory=ourTile>=0 && victimTile>=0 && live.w[ourTile]>=0 && live.w[victimTile]<0;
				bool probe=stillTime[k]>=20 && !e.hidden && !stationaryProbe[k] && d>4500 && d<6100 &&
						   t<cf.col_start+15 && aliveEnemies==1 && (territory || (ambush && enemyShotCount[k]==0));
				double cutoff=e.armed&&!locked?(blind?4550:distracted?4550:ranged?3200:4000):cf.range;
				if(probe)cutoff=std::max(cutoff,6100.);
				if(distracted)cutoff=std::min<double>(cf.range,cutoff+1100);
				if(trajectoryWeight[k]>.36 && !ranged){cutoff+=700;q+=.11*trajectoryWeight[k];}
				bool committed=n==2 && !e.hidden && (o.p[k].st==S_DASH || (o.p[k].cd>cf.delay+3 && !e.armed));
				if(committed && d<6500){cutoff=std::max(cutoff,6500.);q+=.32;}
				if(d>cutoff || q<(e.armed && !locked?(ranged?.87:.76):.68)-(distracted?.21:0)-(probe?.35:0))continue;
				if(!probe && !distracted){
					double recover=0;
					for(int h=2;h<=H;h++)if(e.weapon[h])recover=std::max(recover,1.-.034*h);
					double late=std::max(0.,q-fast);
					if(!e.armed && !locked){
						double danger=o.p[k].cd>cf.delay+5?.28:.65;
						q-=1.55*((1.-std::min(1.,q))*(.34+.35*recover)+late*(danger+.24*recover));
					}else if(!locked)q-=1.55*.28*late;
				}
				if(n==2 && parries>0 && !locked){
					double patience=std::min(1.,parries*.65);
					q-=patience*(.16*(1.-fast)+.34*std::max(0.,q-fast));
				}
				if(n==2 && !e.hidden){
					if(committed)q+=.29;
					if(!committed && !probe){
						double mobile=clip((cf.delay+7.-o.p[k].cd)/7.,0.,1.);
						double avoid=clip((d-1550.)/1600,0.,1.)*mobile;
						if(e.freeAfter>=2 || e.state==S_STUN)avoid*=.12;
						q-=1.5*avoid;
					}
				}
				if(n==2){
					i64 wx,wy;V far=origin+ray*cf.range;
					double miss=clip(1.-.72*fast, .13,1.);
					if(seg_wall(live,std::lround(origin.x),std::lround(origin.y),std::lround(far.x),std::lround(far.y),wx,wy)){
						V mark{double(wx),double(wy)};
						double travel=(mark-origin).len();
						double control=clip((3200.-(mark-e.path[0][impact]).len())/2050.,0.,1.);
						if(travel+radius*.45<d && modelHit[0]<.3 && e.weight[0]>.18)control+=.40;
						q-=0.25*clip((travel-1600)/3200,0.,1.)*(.45+control)*miss;
					}
					bool rearmed=e.weapon[H] || e.weapon[H-4];
					double hold=clip((d-1900)/2400,0.,1.);
					if(rearmed && e.freeAfter<6){
						V future=e.path[0][H];
						double onPath=clip((reach+400.-std::abs((future-origin).dot(ray.side())))/1200.,0.,1.);
						q-=0.15*hold*onPath*(parries?.95:.35)*miss;
					}
				}
				if(probe)q+=.38;
				if(blind)q+=.08;
				if(locked)q+=.11;
				if(distracted){
					bool occupied=e.freeAfter>=3 || e.state==S_THROW || e.state==S_DASH;
					double importance=occupied?1.:clip((fast-.25)/.55,.10,1.);
					q+=importance*(.19-.075*crowdActivity);
					if(!occupied && e.weapon[7])q-=.25*std::max(0.,q-fast);
				}
				if(o.d[k].st==D_GROUND && (e.oldpos-pos(o.d[k])).len()<2400 &&
				   (pos(o.d[k])-e.oldpos).unit().dot(e.oldvel.unit())>.76)q+=.04;
				if(q>best){best=q;aim=ray;shotTarget=k;}
			}
		}
		return {best,aim};
	}
	// Follow our own dart through the proposed movement. A curved return can
	// both cover an escape and put the weapon back in hand sooner.
	void ownFlight(Dart &d,V prev,V end,int h,double &threat) const{
		if(d.st==D_HAND || d.st==D_GONE)return;
		V a=pos(d),b=a;
		if(dart_flying(d.st)){
			auto state=d.st;
			double speed=dart_step_len(cf,d);
			bool reachHome=false;
			if(state==D_OUT){
				speed=std::min<double>(speed,d.left);
				b=a+vel(d)*(.001*speed);
			}else{
				V delta=end-a;double l=delta.len();reachHome=l<=speed;
				b=reachHome?end:a+delta.unit()*speed;
			}
			i64 hx,hy;
			bool drop=(state!=D_CALL || !cf.recall_wall) && seg_wall(live,std::lround(a.x),std::lround(a.y),std::lround(b.x),std::lround(b.y),hx,hy);
			if(drop)b={double(hx),double(hy)};
			if(clipClash(a,b,h))drop=true;
			for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
				auto &e=actor[k];double hit=0;
				for(int m=0;m<NMODEL;m++)
					hit+=e.weight[m]*clip((radius+160-swept(a-e.path[m][h-1],b-e.path[m][h]))/380,0,1);
				if(n==2 && (state==D_BACK || state==D_CALL) && e.weapon[h] && h>=e.freeAfter+2){
					double dist=(a-e.path[0][h]).len();
					if(dist<reach+250 && los(a,e.path[0][h]))hit*=parries?.18:.48;
				}
				threat=std::max(threat,hit*(1-.025*h)*(e.hidden?.4:1.));
			}
			d.x=std::lround(b.x);d.y=std::lround(b.y);d.age++;
			if(drop)d.st=D_GROUND;
			else if(state!=D_OUT && (reachHome || swept(a-prev,b-end)<=cf.catch_r))d.st=D_HAND;
			else if(state==D_OUT){
				d.left-=std::lround(speed);
				if(d.left<=0){d.st=D_BACK;d.age=0;}
			}
		}
		if(d.st==D_GROUND && (pos(d)-end).len()<=cf.pick_r)d.st=D_HAND;
	}
	// The cost of a commitment includes its recovery. Returning weapons,
	// projected attacks, and the landing square are evaluated on the same path.
	// A recall can finish safely at quite short range if the other weapon
	// is grounded too. Estimate when the first opponent could interrupt it.
	double channelRisk(const Obs &o,int duration) const{
		double worst=0;
		for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
			const auto &e=actor[k];
			V q=e.path[0][0];double dist=(q-me).len();
			double gap=std::max(0.,dist-radius);
			int arrive=0;
			while(gap>0 && arrive<16){gap-=std::max<i64>(cf.dart_vmin,cf.dart_v-arrive*cf.dart_dec);arrive++;}
			int armed=0;while(armed<H && !e.weapon[armed])armed++;
			bool sight=los(q,me);
			double shot=arrive+cf.throw_pre+std::max(armed,e.freeAfter);
			if(armed==0 && e.freeAfter<0)shot-=std::min<i64>(cf.delay,-e.freeAfter)*.65;
			double blade=std::max(0.,(dist-reach)/cf.run_v)+cf.kick_pre;
			if(sight && o.p[k].cd<=cf.delay+2 && dist<6400)
				blade=std::min(blade,std::max(0.,(dist-4250)/cf.run_v)+cf.dash_pre+cf.kick_pre+2);
			double interrupt=std::min(sight?shot:40.,blade);
			if(n==2 && !sight){
				double opening=40.;
				for(int h:{1,4,8,12}){
					for(int m:{0,2,6,9,13}){
						if(e.weight[m]<.015)continue;
						V src=e.path[m][h];double dist=(src-me).len();
						if(!los(src,me))continue;
						double melee=h+cf.kick_pre+std::max(0.,(dist-reach)/cf.run_v);
						if(o.p[k].cd<=h+cf.delay && dist<4400 && cell(src+(me-src).unit()*(cf.dash_v*cf.dash_t),h+6)!=C_PIT)
							melee=std::min(melee,double(h+cf.dash_pre+cf.slash_pre+2));
						double flight=h+cf.throw_pre+std::max(0.,(dist-radius)/(.8*cf.dart_v));
						opening=std::min(opening,melee);
						if(e.weapon[h])opening=std::min(opening,flight);
					}
				}
				interrupt=std::max(interrupt,std::min(opening,interrupt+14.));
			}
			worst=std::max(worst,clip((duration+2-interrupt)/7.,0,1.));
		}
		return worst;
	}
	// If we spend a dash first, an empty-handed rival may see its direction
	// in time to dash-kick the landing. Include the window just after our
	// recovery, when our own dash is still on cooldown.
	double dashCounter(V origin,V end,bool abort,const Obs &o,double chance)const{
		if(n!=2 || target<0 || actor[target].hidden)return 0;
		const auto &e=actor[target];bool armed=o.my_dart().st==D_HAND;
		if(e.armed && e.weapon[5])return 0;
		V foe=e.path[0][2];double distance=(end-foe).len();
		if(distance>6500 || (!los(end,foe) && !los(origin,foe)))return 0;
		double risk=0;
		for(int launch:{0,4,6}){
			if(e.freeAfter>launch+1 && e.state!=S_RECALL)continue;
			V source=e.path[0][launch];
			if(e.weight[13]>.16)source=source*.50+e.path[13][launch]*.50;
			V delta=end-source;
			for(int travel:{0,1,2,3}){
				if(travel && o.p[target].cd>cf.delay+launch)continue;
				int hit=travel?launch+cf.dash_pre+travel+cf.kick_pre:launch+cf.kick_pre;
				double phase=clip((hit-cf.dash_pre)/double(cf.dash_t),0.,1.);
				if(o.me().st==S_DASH){
					double pre=std::max<i64>(0,o.me().timer-cf.dash_post-cf.dash_t);
					double steps=std::max(1.,clip(o.me().timer-cf.dash_post,0.,cf.dash_t));
					phase=abort?clip(hit*.65,0.,1.):clip((hit-pre)/steps,0.,1.);
				}else if(o.me().cd)phase=clip(hit/8.,0.,1.);
				V body=origin+(end-origin)*phase;
				V heading=(body-source).unit();
				if(!travel && (body-source).len()>reach+650)continue;
				for(double turn:{-.35,0.,.35}){
					if(!travel && turn!=0)continue;
					V axis=(heading+heading.side()*turn).unit();
					V contact=source;
					if(travel){
						double stride=cf.dash_v*travel+std::max<i64>(0,cf.dash_v-cf.acc)+std::max<i64>(0,cf.dash_v-2*cf.acc);
						contact=source+axis*stride;
						if(!los(source,contact) || cell(contact,hit)==C_PIT)continue;
					}
					V push=body-contact;double gap=push.len();
					if(gap>cf.kick_reach+430 || !los(body,contact))continue;
					V away=gap>200?push.unit():(body-source).unit();
					bool pit=cell(body+away*kickTravel,hit+cf.kick_stun)==C_PIT;
					if(!pit && cell(body+(away+away.side()*.25).unit()*kickTravel,hit+cf.kick_stun)!=C_PIT &&
						 cell(body+(away-away.side()*.25).unit()*kickTravel,hit+cf.kick_stun)!=C_PIT)continue;
					double opportunity=clip((cf.kick_reach+380-gap)/800.,0.,1.);
					opportunity*=pit?1.:.52;
					if(hit<=cf.dash_pre || hit>11)opportunity*=.55;
					if(launch<4 && turn!=0)opportunity*=.74;
					risk=std::max(risk,opportunity);
				}
			}
		}
		double approach=clip(((origin-foe).len()-distance+1050)/1950.,.12,1.);
		if(armed && chance>.65 && o.p[target].cd>=cf.delay+5)approach*=.48;
		if(e.state==S_STUN && e.freeAfter>2)approach*=.23;
		return risk*approach;
	}
	Plan choose(const Obs &o){
		auto &p=o.me();auto &D=o.my_dart();
		Plan best; bool held=D.st==D_HAND;
		if(p.st==S_RECALL){
			bool safe=cell(me,std::max<i64>(0,p.timer-1))!=C_PIT;
			if(channelRisk(o,p.timer)>.68)safe=false;
			for(int h=1;h<=std::min<i64>(H,p.timer);h++)for(auto &f:flights[h])
				if(swept(f.a-me,f.b-me)<radius+100 && (f.model<7 || f.confidence>.52))safe=false;

			if(safe)return {Action{},0};
		}
		if(p.st!=S_FREE && p.st!=S_THROW && p.st!=S_THROWN && p.st!=S_DASH && p.st!=S_RECALL)return {{},0};
		bool cancelRecall=p.st==S_RECALL;
		bool movingDash=cf.dash_slash && p.st==S_DASH && p.timer>cf.dash_post && p.timer<=cf.dash_t+cf.dash_post;
		bool speculativeParry=false;
		if(n==2 && held && p.st==S_FREE && target>=0 && o.p[target].vis &&
		   o.p[target].st==S_FREE && o.d[target].st==D_HAND){
			const auto &foe=actor[target];
			double reachFromLastView=cf.slash_reach+(cf.delay+cf.slash_pre+1)*cf.run_v;
			if((pos(o.p[target])-me).len()>reachFromLastView){
				Body stop{p.x,p.y,p.vx,p.vy};
				int impact=std::min<int>(H,cf.slash_pre);
				for(int tick=0;tick<impact;tick++)move(stop,{});
				double contactMass=0.;
				for(int m=0;m<NMODEL;m++)
					if((foe.path[m][impact]-pos(stop)).len()<=cf.slash_reach+cf.run_v*.5)
						contactMass+=foe.weight[m];
				// A visible dash or dart is handled normally. Only commit to a
				// blind midrange swing if the motion forecasts support contact.
				speculativeParry=contactMass<.20;
			}
		}
		for(auto &candidate:candidates)candidate.plan.score=-1e20;
		double riskRecall=D.st==D_GROUND?channelRisk(o,cf.recall_pre):1.;
		bool saving=n==2 && D.st==D_GROUND && recoveryRoute;
		double previousExposure=aliveEnemies>=2?exposureToCrowd(me,6,o):0.;
		auto shot=aimThrow(o,me);
		V navDir=(goal-me).unit();
		std::vector<V> choices=dirs;choices.push_back(navDir);choices.push_back({});
		if(target>=0){V chase=(actor[target].path[0][5]-me).unit();choices.push_back(chase);choices.push_back(chase.side());choices.push_back(chase.side()*-1);}
		if(saving && !planCall){
			V marker=pos(D),forward=(marker-me).unit();choices.push_back(forward);
			double spread=std::min(.48,cf.pick_r/std::max(1.,(marker-me).len()));
			choices.push_back((forward+forward.side()*spread).unit());
			choices.push_back((forward-forward.side()*spread).unit());
		}
		int horizon=9;
		for(int method=0;method<5;method++){
			bool dash=method==1,shotNow=method==2,bladeNow=method==3,recall=method==4;
			if(dash && ((p.st!=S_FREE && !cancelRecall)||p.cd>0))continue;
			if(shotNow && shotTarget<0)continue;
			if(bladeNow && p.st!=S_FREE && !movingDash && !cancelRecall)continue;
			if(bladeNow && speculativeParry)continue;
			if(recall && (!cf.recall || p.st!=S_FREE || D.st!=D_GROUND))continue;
			int count=(bladeNow||recall)?1:choices.size();
			int variants=(n==2 && (method==0||shotNow) && p.st!=S_DASH)?5:1;
			for(int code=0;code<count*variants;code++){
				int j=code%count,variant=code/count;
				if(variant && j>=24)continue;
				V dir=choices[j],second=dir;
				if(variant==1)second=(dir+dir.side()).unit();
				if(variant==2)second=(dir-dir.side()).unit();
				if(variant==3)second=dir.side();
				if(variant==4)second=dir.side()*-1;
				if((dash || (cancelRecall && method==0)) && dir.len()<.5)continue;
				V aim=shotNow?shot.second:dash?dir:V{};
				Body b{p.x,p.y,p.vx,p.vy};
				Dart own=D;
				if(cancelRecall)own.st=D_GROUND;
				int recovery=H+1;double returnThreat=0;
				Action a;double cost=0,hitDanger=0,chance=0,nearD=1e10,pressure=0,unseen=0,kickRisk=0;
				bool running=dash||p.st==S_DASH;
				int timer=dash?cf.dash_pre+cf.dash_t+cf.dash_post:p.timer;
				V dashDir=dash?dir:V{p.ax*.001,p.ay*.001};
				V end=me;double block=0,goalVal=0,counterWindow=0,denial=0,interceptWindow=0;int blocked=-1;
				for(int h=1;h<=horizon;h++){
					V prev=pos(b),v=(h<=4?dir:second)*cf.run_v;
					bool dashTravel=running && !bladeNow && timer>cf.dash_post && timer<=cf.dash_post+cf.dash_t;
					bool air=dashTravel && timer>cf.dash_post+1;
					if(dashTravel)v=dashDir*cf.dash_v;
					else if((running && timer>0)||bladeNow||recall)v={};
					else if((shotNow && h<=cf.throw_pre+cf.throw_post)||((p.st==S_THROW ||p.st==S_THROWN)&& h<=p.timer+(p.st==S_THROW?cf.throw_post:0)))v=v*(cf.throw_move*.01);
		
					move(b,v,dashTravel);
					if(dashTravel && !air){b.vx=rdiv(b.vx*cf.run_v,cf.dash_v);b.vy=rdiv(b.vy*cf.run_v,cf.dash_v);}
					end=pos(b);timer--;
					if(!air && cell(end,h-1)==C_PIT){
						bool forced=(dash||p.st==S_DASH||bladeNow||recall||h<=2);
						cost+=forced?2000./h:95./h;
						if(!forced){end=prev;break;}
					}
					if(!held && !recall){
						ownFlight(own,prev,end,h,returnThreat);
						if(own.st==D_HAND)recovery=std::min(recovery,h);
					}
					if(bladeNow && h==(held?cf.slash_pre:cf.kick_pre)){
						chance=blade(end,h,aim,!held);
						for(auto &f:flights[h]){
							V diff=f.a-end;double dd=diff.len();
							bool incoming=swept(f.a-prev,f.b-end)<radius+240;
							if(!incoming && h<horizon)for(const auto &follow:flights[h+1])
								if(follow.k==f.k && follow.model==f.model && swept(follow.a-end,follow.b-end)<radius+180)incoming=true;
							if(cf.block && held && dd<=reach && los(end,f.a)){
								double ownerDistance=(f.a-actor[f.k].path[0][h]).len();
								double keepAway=clip((ownerDistance-1500)/3400.,0,1.);
								if(o.d[f.k].st==D_OUT && o.d[f.k].left>3200)keepAway*=.62;
								if(f.model!=0)keepAway=0;
								if(f.confidence<1. && f.confidence<0.4)continue;
								bool aligned=chance<.28 || diff.unit().dot(aim)>.68;
								if(aligned && (incoming || keepAway>.15) && (blocked<0 || incoming || keepAway>denial)){
									blocked=f.k;aim=diff.unit();
									block=incoming?(ownerDistance>4350?1.2:1.)*f.confidence:0;
									denial=keepAway;
								}
							}
						}
					}
					if(cf.dash_slash && running && !bladeNow && dashTravel && air){
						Body finish=b;move(finish,{});
						if(cell(pos(finish),h)!=C_PIT){
							move(finish,{});
							if(cell(pos(finish),h+1)!=C_PIT){
								V dummy;bool kick=!held && own.st!=D_HAND;
								chance=std::max(chance,blade(pos(finish),std::min(H,h+2),dummy,kick));
							}
						}
					}
					if(method==0 && !running && target>=0 && (h==2 || h==4) &&
					   (held || own.st==D_HAND) && (end-actor[target].path[0][h+2]).len()<2350){
						Body stop=b;move(stop,{});move(stop,{});
						V angle{};
						double swing=blade(pos(stop),h+2,angle);
						bool unarmed=!actor[target].weapon[h] && !actor[target].weapon[h+2];
						double bonus=(unarmed?1.:.35)*(h==2?1.:.78);
						if(cell(pos(stop),h+2)!=C_PIT)counterWindow=std::max(counterWindow,swing*bonus);
					}
					for(auto &f:flights[h]){
						if(held && method==0 && !running && f.model==0 && h>=3 && h<=5){
							double offset=(f.a-end).len();
							if(offset<reach-120 && los(end,f.a)){
								double gap=(f.a-actor[f.k].path[0][h]).len();
								interceptWindow=std::max(interceptWindow,clip((gap-2200)/3200,0,1.)*(1.-.09*h));
							}
						}
						if(f.k==blocked && h>=(held?cf.slash_pre:cf.kick_pre))continue;
						double l=swept(f.a-prev,f.b-end);
						double risk=f.confidence*clip((radius+390-l)/390,0,1.7);
						hitDanger=std::max(hitDanger,risk*(1.-.047*(h-1)));
					}
					double incoming=0;
					for(const auto &l:lunges[h]){
						V d=end-l.center;double length=d.len();
						if(length>reach+390)continue;
						double danger=l.weight*clip((reach+390-length)/820,0,1.2);
						if(l.kick){
							bool bad=cell(end+d.unit()*kickTravel,h+cf.kick_stun)==C_PIT;
							int recovery=std::min<int>(H,h+cf.kick_stun);
							bool counter=actor[l.k].weapon[recovery] || o.d[l.k].st==D_BACK || o.d[l.k].st==D_CALL;
							double severity=bad?4.8:counter?3.3:1.45;
							kickRisk=std::max(kickRisk,danger*severity*(1.-.035*h));
						}else incoming=std::max(incoming,danger*2.);
					}
					for(const auto &f:shadows[h]){
						double l=swept(f.a-prev,f.b-end);
						incoming+=f.w*clip((radius+180-l)/520,0,1.);
					}
					unseen=std::max(unseen,incoming*(1.-.048*h));
					for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy){
						const auto &e=actor[k];V q=e.path[0][h];
						double d=(q-end).len();
						if(h<=5)nearD=std::min(nearD,d);
						if(d<3400 && !e.weapon[h] && (e.state!=S_STUN || e.freeAfter<h)){
							V landing=end+(end-q).unit()*(kickTravel);
							bool bad=cell(landing,h+cf.kick_stun)==C_PIT;
							kickRisk=std::max(kickRisk,clip((3000-d)/1350,0,1.5)*(bad?1.:.30)*(1.-.035*h));
						}
						if(d<3300 && !e.weapon[h] && h<=7 && (running||bladeNow||shotNow)){
							pressure=std::max(pressure,clip((2400-d)/1000,0,1.)*.55);
						}
						if(d<5000 && e.weapon[h]){
							double meleeRisk=clip((2450-d)/1200,0,1.45);
							pressure=std::max(pressure,meleeRisk*(1.-.035*h));
						}
					}
					if(h==4)goalVal=(navigation(end)-navigation(me))*.002;
				}
				cost-=counterWindow*35+interceptWindow*17;
				if(n==2 && held && target>=0 && method==0 && !running && actor[target].armed){
					auto &e=actor[target];V toward=(e.oldpos-me).unit();
					const auto &p=history[std::max<int>(0,t-cf.delay)%HISTORY];
					double anticipated=(end-pos(p)-vel(p)*7.).dot(toward.side());
					double d=(e.oldpos-me).len();
					cost-=13*clip((6800-d)/2200.,0,1.)*clip(std::abs(anticipated)/1000.,0.,2.2);
				}
				if(n==2 && target>=0 && held && !actor[target].hidden && actor[target].armed){
					V enemy=actor[target].oldpos,delta=end-enemy;
					int dest=index(end);
					if(dest>=0 && border[dest]<3 && delta.len()<7000 && los(end,enemy)){
						double open=sidestepRoom(end,delta.unit().side(),horizon);
						double pressure=clip((7000-delta.len())/2300.,0.,1.);
						if(!ambush && !bladeNow && !shotNow)cost+=16*(1.-open)*pressure;
					}
				}
				if(saving){
					double progress=navigation(end)-navigation(me);
					cost-=1.8*progress*.012;
					if(!planCall && recovery<=horizon){
						double timing=clip((horizon+2.-recovery)/horizon,.24,1.);
						auto &e=actor[target];V victim=e.path[0][std::min(H,recovery)];
						double defend=e.weapon[std::min(H,recovery)] && los(victim,end)
							?clip((3400-(victim-end).len())/1500.,0.,1.):0.;
						if(e.freeAfter>recovery || (contact==EnemyParry && t-contactFrame+recovery<=cf.slash_post))defend=0;
						cost-=64*(1.-.65*defend)*(.65+.35*timing);
					}
					if(planCall && recall){
						double distance=(recoveryGoal-me).len();
						bool shield=target>=0 && !los(me,actor[target].oldpos);
						if(distance<950 || shield)cost-=64*(shield?.94:.65)*clip(1.3-riskRecall,.45,1.);
					}
					if(recall && n==2 && !los(actor[target].oldpos,me) && riskRecall<.26)
						cost-=47*clip(((pos(D)-me).len()-1200)/2600.,0.,1.);
					if(recall && !planCall && (recoveryGoal-me).len()<2000)cost+=24;
					if(lostSince>=0 && t-lostSince>18 && recall && riskRecall<.55 &&
						!los(me,actor[target].oldpos))cost-=24;
					if(dash && recovery>4 && actor[target].armed && actor[target].freeAfter<4){
						V enemy=actor[target].path[0][7];
						if(los(end,enemy))cost+=32*clip((4100-(enemy-end).len())/1550.,0.,1.);
					}
				}
				if(n==2 && target>=0 && D.st==D_GROUND && contact==EnemyParry &&
				   t-contactFrame<cf.slash_post && recovery<=horizon){
					double window=cf.slash_post-(t-contactFrame);
					cost-=48*clip((window+1-recovery)/3.,0.,1.);
				}
				if(n==2 && held && target>=0 && narrowCore>.1 && !shotNow){
					int orig=index(me),dest=index(end),theirs=index(actor[target].oldpos);
					if(orig>=0 && dest>=0 && theirs>=0 && refuge[orig]>=0 && refuge[dest]>=0){
						double danger=clip((t+60.)/200.,.33,1.)*narrowCore;
						if(live.w[orig]<0 && live.w[dest]>=0 && live.w[theirs]>=0)
							cost+=34*danger*(1.-clip(chance,0.,1.));
						if(live.w[orig]>=0 && live.w[theirs]<0 && (me-actor[target].oldpos).len()>5600)
							cost+=34*.016*danger*(refuge[dest]-refuge[orig]);
					}
				}
				if(n==2 && target>=0 && o.d[target].st!=D_HAND){
					auto &e=actor[target];double danger=0;
					for(int h:{2,5,8}){
						double armed=armedMass[target][h+std::min<i64>(t,cf.delay)];
						V q=e.path[0][h];
						if(armed>.07 && los(q,end)){
							double d=(end-q).len();
							double entering=clip(((me-q).len()-d+550)/1450.,.18,1.55);
							danger=std::max(danger,clip((4800-d)/1550.,0.,1.8)*entering*armed);
						}
					}
					cost+=62*danger*(dash||shotNow||recall||(!held && recovery>5)?1.:bladeNow && chance>.65?.16:.45);
				}
				if(n==2 && target>=0 && !dash && !recall && !shotNow && !actor[target].armed &&
				   actor[target].freeAfter<4 && o.me().cd>0 && o.me().cd+14>=cf.dash_cd){
					double risk=dashCounter(me,end,bladeNow,o,chance);
					double scale=p.st==S_DASH?72:22;
					if(bladeNow && held)scale*=clip(1.24-chance,.14,1.);
					cost+=scale*risk;
				}
				if(variant)cost+=variant<3?1.5:2.5;
				cost+=hitDanger*190+pressure*(shotNow?41:held?10:recovery<6?43:80)+kickRisk*32+unseen*32;
				if(!held){
					if(recovery<=horizon){
						cost-=18-1.2*recovery;
						if(target>=0 && actor[target].state==S_STUN && recovery<=actor[target].freeAfter+1)cost-=25;
					}
					if(D.st==D_GROUND && target>=0 && o.d[target].st==D_GROUND){
						auto &e=actor[target];
						double race=(pos(o.d[target])-e.oldpos).len();
						double eta=std::max(0.,(race-cf.pick_r)/cf.run_v-cf.delay*.6);
						if(e.state==S_STUN)eta=std::max(eta,double(e.freeAfter));
						double sep=(end-e.path[0][6]).len();
						if(recovery<=6 && (end-pos(D)).len()<2000 && eta<10)
							cost-=dash?35:14;
						if(recovery>eta+2 && sep<3900)
							cost+=clip((3900-sep)/1300,0,2.2)*26;
					}
					cost-=returnThreat*52;
				}
				if(bladeNow)cost-=denial*78+chance*(held?95:73)+block*(nearD<4300?16:35)-25;
				if(dash){
					int dest=index(goal);
					double dist=target<0?15000:(actor[target].oldpos-end).len();
					if(target>=0 && dest>=0 && live.w[dest]<0 && live.c[dest]==C_GRASS &&
					   dist>4700 && !actor[target].hidden && t<cf.col_start-40){
						cost-=clip((navigation(end)-navigation(me))*.014,0,12.+coverCount[dest]*.85);
					}
					if(cell((me+end)*.5)==C_PIT && navigation(end)-navigation(me)>1900)cost-=9;
					double reward=target>=0 && !actor[target].armed && !actor[target].weapon[8]?95:34;
					if(!held)reward=target>=0 && !actor[target].armed?88:59;
					if(n==2 && target>=0 && actor[target].armed && !actor[target].hidden && los(me,actor[target].oldpos)){
						double range=(actor[target].oldpos-end).len();
						double locked=clip((7200-range)/1950.,0,1.);
						cost+=110*locked*clip(1.-chance,0.,1.);
					}
					if(n==2 && target>=0 && !actor[target].armed && recovery>4){
						cost+=110*dashCounter(me,end,false,o,chance);
						if(held && o.p[target].cd<=cf.delay+2 && actor[target].freeAfter<2){
							double gap=(end-actor[target].path[0][6]).len();
							double contact=clip((4700-gap)/1950.,0.,1.);
							cost+=42*contact*(actor[target].state==S_DASH?.3:1.);
						}
					}
					cost+=33-chance*reward;
					for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy && (actor[k].armed || actor[k].weapon[8])){
						auto &e=actor[k]; double d0=(e.path[0][0]-me).len(),d1=(e.path[0][7]-end).len();
						double overextend=clip((7800-d1)/1800,0,2)*clip((d0-d1+1000)/1500,0,2)*26;
						double danger=overextend*(!held && recovery<=5 && o.d[k].st==D_GROUND?.32:1.);
						cost+=danger*(!held && chance>1.40?.32:1.);
					}
				}
				if(n==2 && held && target>=0 && !actor[target].armed && !actor[target].weapon[7] && !shotNow){
					V q=actor[target].path[0][5];double d0=(me-q).len(),d1=(end-q).len();
					double ideal=actor[target].state==S_RECALL?2650.:2600.;
					cost+=0.42*(std::abs(d1-ideal)-std::abs(d0-ideal))*.014;
					if(!dash && method==0 && d1<3200 && d1>2100)cost-=0.42*4;
				}
				if(!held && dart_flying(D.st) && own.st==D_GROUND && recovery>horizon && n==2){
					double gap=(end-pos(own)).len();
					double contest=target>=0?clip((3700.-(pos(own)-actor[target].path[0][horizon]).len())/2250.,0.,1.):0;
					cost+=32*clip((gap-750)/2500.,0.,1.5)*(.58+contest);
				}
				if(shotNow){
					cost+=(actor[shotTarget].armed?67:52)-shot.first*79;
					V a=me,b=me+shot.second*cf.range;i64 wx,wy;
					if(seg_wall(live,std::lround(a.x),std::lround(a.y),std::lround(b.x),std::lround(b.y),wx,wy)){
						V hit{double(wx),double(wy)};
						if((hit-me).len()>2400 && cell(hit)==C_PIT)cost+=6;
					}
				}
				if(recall){
					double travel=(pos(D)-me).len()/cf.run_v;
					if(!los(pos(D),me) || cell((pos(D)+me)*.5)==C_PIT)travel+=9;
					cost+=20+47*riskRecall-clip((travel-5)*1.55,0,100);
				}
				cost-=goalVal+(navigation(end)-navigation(me))*.0042;
				int id=index(end);if(id>=0){
					int remaining=std::max<i64>(0,(dash?cf.dash_cd:p.cd)-horizon);
					int last=std::max(walkLatest[id],jumpLatest[id]-remaining);
					int slack=last-t-horizon;
					if(walkLatest[id]>-9000 || jumpLatest[id]>-9000){
						cost+=clip((9.-slack)/9.,0.,1.)*37;
						cost+=clip(-slack/5.,0.,1.)*280;
					}
					cost-=std::min(3,border[id])*1.7+permanent[id]*.75*clip((t+15.)/110.,.25,1.);
					auto fall=wave_fall_step(cf,live.w[id]);
					if(fall>=0)cost+=clip(35.-(fall-t),0,70)*1.2;
					if(live.c[id]==C_GRASS && held && p.expose<10 && method==0)cost-=12;
					int origin=index(me);
					if(held && origin>=0 && refuge[id]>=0 && refuge[origin]>=0 &&
					   t>cf.col_start-120 && target>=0){
						double danger=clip((t-cf.col_start+120)/155.,0.,1.);
						cost+=0.27*(refuge[id]-refuge[origin])*danger;
					}
				}
				if(D.st==D_GROUND){
					if(seekPickup)cost+=((end-pickupPoint).len()-(me-pickupPoint).len())*.009;
					else{
						cost+=9.*(channelSite(end,6)-channelSite(me,2));
						if(recall && riskRecall<.6)cost-=18;
					}
				}
				if(target>=0){
					auto &e=actor[target];V q=e.path[0][horizon];
					bool armedEnd=held && !shotNow;
					double d0=(q-me).len(),d1=(q-end).len(),ideal=armedEnd?(e.armed?7200:3400):7500;
					cost+=(std::abs(d1-ideal)-std::abs(d0-ideal))*(armedEnd?.003:.012);
					if(e.hidden && e.armed && !ambush && d1<4500)cost+=clip((4900-d1)/1200,0,2.3)*10;
					if(aliveEnemies==1 && held && e.armed && (!e.hidden || !ambush) && !shotNow && !bladeNow && !dash && d0<10500){
						V axis=(me-e.oldpos).unit().side();
						// Compare our position against both the stopped and linear
						// forecasts available to a thrower several ticks ago.
						const auto &seen=history[std::max<int>(0,t-cf.delay)%HISTORY];
						double pastVel=axis.dot(vel(seen)), lateral=axis.dot(end-pos(seen));
						double offset=std::abs(lateral);
						double linear=std::abs(lateral-(cf.delay+horizon)*pastVel);
						double miss=std::min(offset,linear);
						cost-=11*(clip(miss/850.,0,2.)+.30*clip(std::abs(axis.dot(end-me))/950.,0,2.));
						if(cell(end,horizon)==C_GRASS && p.expose==0 && d1>cf.see_r+300)cost-=4;
					}
					if((e.armed || e.weapon[8]) && d0<9100 && !ambush){
						const int seen=std::max<int>(0,t-cf.delay-2);
						auto &past=history[seen%HISTORY];
						V axis=(pos(past)-e.oldpos).unit().side();
						double sideDist=std::abs(axis.dot(end-pos(past)));
						cost-=clip(sideDist/1000,0,2.7)*10;
						if(!bladeNow && !shotNow)cost+=clip((5200-d1)/1600,0,1.8)*12;
						if(shotNow)cost+=clip((4800-d0)/1600,0,1)*3;
					}
				}
				if(aliveEnemies>=2){
					double exposure=exposureToCrowd(end,6,o,shotNow||bladeNow||dash||recall);
					cost+=(32)*(exposure-previousExposure);
					if(shotNow)cost+=(29)*exposure*clip(1.25-shot.first,0.,1.);
					int close=0;
					for(int u=0;u<n;u++)if(actor[u].valid && actor[u].enemy && (actor[u].armed || actor[u].weapon[8])){
						const auto &e=actor[u];double d=(end-e.path[0][6]).len();
						bool cover=cell(end,6)==C_GRASS && held && !shotNow && p.expose<6 && d>cf.see_r+300;
						cost+=clip((6100-d)/1300,0,2.8)*(cover?2:12);
						if(d<5300 && !cover && los(end,e.path[0][6]))close++;
						if(!cover && e.armed && los(end,e.path[0][6]) && d<6800){
							const auto &old=history[std::max<int>(0,t-cf.delay)%HISTORY];
							V side=(pos(old)-e.oldpos).unit().side();
							double walk=side.dot(end-pos(old));
							double offset=std::min(std::abs(walk),std::abs(walk-side.dot(vel(old))*(horizon+cf.delay)));
							cost-=attention[u][s]*clip(offset/800.,0,2.)*8;
						}
					}
					if(close>=2 && (shotNow||bladeNow||dash))cost+=33;
					if(held && !p.expose && cell(me)==C_GRASS && cell(end,horizon)==C_GRASS && method==0){
						bool stayHidden=true;
						for(int k=0;k<n;k++)if(actor[k].valid && actor[k].enemy &&
							(end-actor[k].path[0][6]).len()<cf.see_r+350)stayHidden=false;
						if(stayHidden)cost-=7;
					}
					if(shotNow){
						double isolation=0;
						for(int k=0;k<n;k++)if(k!=shotTarget && actor[k].valid && actor[k].enemy && actor[k].weapon[6]){
							double d=(end-actor[k].path[0][7]).len();
							if(los(end,actor[k].path[0][7]))isolation=std::max(isolation,clip((7500-d)/3000.,0.,1.));
						}
						cost+=15*isolation;
					}
					if(shotNow && close>0 && attention[shotTarget][s]>.34)cost+=crowdActivity*8;
					if(close>0 && shotNow && actor[shotTarget].armed && nearestOther[shotTarget]>4500)cost+=8;
					if(ambush && close<2 && (shotNow||dash))cost+=crowdActivity*5;
				}
				if(n>4)for(int u=0;u<n;u++)if(actor[u].valid&&!actor[u].enemy)
					cost+=clip((1750-(end-actor[u].path[0][6]).len())/850,0,2)*11;
				const int sector=std::lround(std::atan2(dir.y,dir.x)*8./6.28318530718+8)%8;
				const int bin=dash ? 9+sector
							: shotNow ? 17+sector/2
							: bladeNow ? 21
							: recall ? 22
							: dir.len()<.1 ? 8 : sector;
				if(-cost>candidates[bin].plan.score){
					a=command((bladeNow||recall)?V{}:dir,method==0?A_NONE:dash?A_DASH:shotNow?A_THROW:bladeNow?A_MELEE:A_RECALL,aim);
					candidates[bin]={{a,-cost},second};
					if(-cost>best.score)best={a,-cost};
				}
			}
		}
		return playOut(o,best,0.6);
	}

    Action avoidObservedKick(const Obs& o, Action action) const {
        if(n!=2 || target<0 || !cf.dash_slash || o.me().st!=S_FREE ||
           (action.act!=A_NONE && action.act!=A_THROW) || !o.p[target].vis ||
           o.p[target].st!=S_DASH || o.d[target].st==D_HAND) return action;
        const Lunge* kick=nullptr;
        for(const auto& l:lunges[1]) if(l.observed && l.kick && l.k==target) {kick=&l;break;}
        if(!kick) return action;
        auto endpoint=[&](const Action& a){
            Body b{o.me().x,o.me().y,o.me().vx,o.me().vy};
            V direction{a.mx*.001,a.my*.001};
            if(direction.len()>1.) direction=direction.unit();
            move(b,direction*(cf.run_v*(a.act==A_THROW?cf.throw_move*.01:1.)));
            return pos(b);
        };
        auto lethal=[&](V end){
            const V push=end-kick->center;
            if(push.len()>cf.kick_reach || !los(end,kick->center)) return false;
            Player p=o.me();p.x=std::lround(end.x);p.y=std::lround(end.y);
            if(!scale_to(std::lround(push.x),std::lround(push.y),cf.kick_v,p.vx,p.vy)) return true;
            p.timer=cf.kick_stun;
            return cell(stunEnd(p),cf.kick_stun)==C_PIT;
        };
        if(!lethal(endpoint(action))) return action;
        double best=-1e15;
        Action replacement=action;
        for(const auto& choice:candidates){
            const auto& candidate=choice.plan;
            if(candidate.score<=-1e10 || (candidate.a.act!=action.act && candidate.a.act!=A_NONE)) continue;
            V end=endpoint(candidate.a);
            if(cell(end)==C_PIT || lethal(end)) continue;
            bool hit=false;
            for(const auto& f:flights[1])
                if(f.model==0 && f.confidence>=.8 && swept(f.a-me,f.b-end)<radius) hit=true;
            if(hit) continue;
            const double score=candidate.score-(candidate.a.act==action.act?0.:12.);
            if(score>best){best=score;replacement=candidate.a;}
        }
        return replacement;
    }

    int lastCounterSwing=-1000;
    Action interceptReturnRush(const Obs& o,Action selected){
        if(n!=2 || t<cf.delay || selected.act!=A_NONE || o.me().st!=S_FREE ||
           o.my_dart().st!=D_HAND || !cf.dash_slash || t-lastCounterSwing<=cf.dash_cd)
            return selected;
        const int k=1-s;
        const auto& rival=o.p[k];
        if(!rival.vis || rival.st!=S_FREE || rival.cd>cf.delay || o.d[k].st!=D_BACK)
            return selected;
        const int hit=int(cf.slash_pre),release=hit+int(cf.slash_post);
        if(hit<1 || hit>4 || release>H)return selected;
        Body hold{o.me().x,o.me().y,o.me().vx,o.me().vy};
        V strike=me;
        for(int h=1;h<=release;h++){
            V before=pos(hold);move(hold,{});
            V after=pos(hold);
            if(cell(after,h-1)==C_PIT)return selected;
            for(const auto& flight:flights[h])
                if(flight.k==k && flight.model==0 && flight.confidence>=.8 &&
                   swept(flight.a-before,flight.b-after)<radius+80)return selected;
            if(h==hit)strike=after;
        }
        const V delta=pos(rival)-strike;
        const double gap=delta.len();
        if(gap<cf.slash_reach || gap>cf.slash_reach+cf.run_v*cf.delay || !los(strike,pos(rival)))
            return selected;
        // An imminent kick and a possible contact at blade impact must both
        // be reachable from the rival's legal, delayed observation.
        const auto contactAt=[&](int h){
            for(const auto& l:lunges[h])
                if(l.k==k && l.kick && (l.center-strike).len()<=cf.slash_reach && los(strike,l.center))
                    return true;
            return false;
        };
        if(!contactAt(1) || !contactAt(hit))return selected;
        V aim=delta.unit();
        const Player& prior=history[(t-1)%HISTORY];
        if(prior.st==S_DASH){
            const V entry=V{double(prior.ax),double(prior.ay)}.unit();
            // A rival reacting to the visible dash can cross the observed
            // bearing before the blade lands. Cover the forward approach.
            if(entry.dot(aim)>.40 && std::abs(delta.dot(entry.side()))<=cf.slash_reach+cf.run_v)
                aim=(entry*2.+aim).unit();
        }
        lastCounterSwing=t;
        return command({},A_MELEE,aim);
    }

    Action releaseMotion{};
	int releaseEnd=-1;V followShot;
	// A stationary defender can only block the dart at the start of a tick.
	// If one flight segment starts outside blade reach and ends inside the
	// body hit radius, there is no parry point on any preceding segment.
	bool gapShot(const Obs &o,Action &a){
		if(t<releaseEnd && o.me().st==S_THROW){
			a=releaseMotion;a.act=A_NONE;return true;
		}
		if(n==2 && target>=0 && t>=releaseEnd && t<releaseEnd+3 && releaseEnd>0 &&
		   o.my_dart().st==D_OUT && o.d[target].st==D_HAND && o.p[target].st!=S_THROW && (me-actor[target].oldpos).len()>1850){
			Body b{o.me().x,o.me().y,o.me().vx,o.me().vy};move(b,followShot*cf.run_v);
			if(cell(pos(b),1)!=C_PIT && (a.act==A_NONE || o.me().st==S_THROWN)){
				a=command(followShot);return true;
			}
		}
		if(n!=2 || target<0 || o.me().st!=S_FREE || o.my_dart().st!=D_HAND ||
		   !actor[target].armed || actor[target].hidden || stillTime[target]<24)return false;
		const auto &e=actor[target];
		V victim=e.oldpos,delta=victim-me;double gap=delta.len();
		if(gap<1750 || gap>5600 || !los(me,victim) || e.oldvel.len()>30)return false;
		if(o.p[target].st!=S_FREE || o.d[target].st!=D_HAND)return false;
		if(enemyShotCount[target]>0 && (stillTime[target]<75 || enemyShotCount[target]>1))return false;
		const auto &p=o.me();V forward=delta.unit();
		double finalRange=0,nearest=1e10,passed=0;
		for(int age=0;age<9;age++){
			double speed=std::max<double>(cf.dart_vmin,cf.dart_v-age*cf.dart_dec);
			double lo=passed+cf.slash_reach+4,hi=passed+speed+radius-4;
			if(hi<lo)break;
			double center=(lo+hi)*.5;
			double cost=std::abs(gap-center);
			if(center>2550)continue;
			if(center>1400 && cost<nearest){nearest=cost;finalRange=center;}
			passed+=speed;
		}
		if(finalRange<=0)return false;
		if(nearest>290 && (stillTime[target]<34 || (enemyShotCount[target] && gap>3950)))return false;
		double best=-1e20;V movement{},ray{};
		if(nearest<=340){
			for(double tilt:{0.,.5,-.5,1.,-1.}){
				for(int sign:{1,-1}){
					V dir=(forward+forward.side()*tilt).unit()*sign;
					for(int mag=0;mag<=40;mag++){
						V m=dir*(mag/40.);
						Body b{p.x,p.y,p.vx,p.vy};
						bool valid=true;
						for(int j=0;j<cf.throw_pre;j++){
							move(b,m*(cf.run_v*cf.throw_move*.01));
							if(cell(pos(b),j)==C_PIT){valid=false;break;}
						}
						if(!valid)continue;
						V origin=pos(b);double distance=(origin-victim).len();
						double run=0,margin=-1e8;
						for(int age=0;age<5;age++){
							double speed=std::max<double>(cf.dart_vmin,cf.dart_v-age*cf.dart_dec);
							double d=distance-run;
							if(d<=reach)break;
							margin=std::max(margin,std::min(d-reach,radius-std::abs(d-speed)));
							run+=speed;
						}
						if(margin>best && margin>2 && los(origin,victim)){
							best=margin;movement=m;ray=(victim-origin).unit();
						}
					}
				}
			}
		}
		if(best>2 && nearest<340 && (finalRange>2800 || gap<finalRange+350)){
			a=command(movement,A_THROW,ray);releaseMotion=a;followShot=ray;releaseEnd=t+cf.throw_pre;return true;
		}
		if(stillTime[target]<34 || nearest<60 || gap<2300 || a.act==A_MELEE)return false;
		// Enter a shooting band from clear ground. Reassess after every step.
		V direction=forward*(gap>finalRange?1.:-1.);
		double mag=clip(nearest/cf.run_v,.15,1.);
		Body b{p.x,p.y,p.vx,p.vy};move(b,direction*(cf.run_v*mag));
		if(cell(pos(b),1)!=C_PIT && (pos(b)-victim).len()>1950 &&
		   (pos(b)-me).len()>40 && los(pos(b),victim)){
			a=command(direction*mag);return true;
		}
		return false;
	}
	Action decide(const Obs &o){
		t=o.t;me=pos(o.me());
		history[t%HISTORY]=o.me();histD[t%HISTORY]=o.my_dart();
		if(!o.me().alive)return {};
		terrain();noticeContact(o);predict(o);navigate(o);speculate(o);
		ambush=cell(me)==C_GRASS && o.me().expose==0 && o.my_dart().st==D_HAND;
		if(target>=0 && (actor[target].path[0][0]-me).len()<cf.see_r)ambush=false;
		auto a=avoidObservedKick(o,choose(o).a);
		if(a.act==A_THROW){
			Body b{o.me().x,o.me().y,o.me().vx,o.me().vy};
			V v=V{double(a.mx),double(a.my)}.unit()*(cf.run_v*cf.throw_move*.01);
			for(int i=0;i<cf.throw_pre;i++)move(b,v);
			auto aim=aimThrow(o,pos(b));
			if(shotTarget>=0 && stillTime[shotTarget]>=20 && (actor[shotTarget].oldpos-me).len()>4100)
				stationaryProbe[shotTarget]=true;
			if(aim.first>0){a.ax=std::lround(1000*aim.second.x);a.ay=std::lround(1000*aim.second.y);}
		}
		gapShot(o,a);
		a=interceptReturnRush(o,a);
		histA[t%HISTORY]=a;return a;
	}
};

}
using namespace dart;

// Re-run the rules from the actual spawn points. A projected route is usable
// only as long as the observations available to this seat continue to match.
struct Bot {
    using Clock=std::chrono::steady_clock;
    struct Frame { Obs view; Action action; };
    std::vector<Frame> plan;
    ranked_defense::Bot defense;
    int seat=0;

    static Game opening(const GameInfo& gi) {
        Game g(gi.cfg,gi.map,false,0);
        for(int k=0;k<2;++k){
            auto& p=g.p[k];p.px=p.x=g.spx[k]=gi.spx[k];p.py=p.y=g.spy[k]=gi.spy[k];
            p.face=iatan2(g.M().height()/2-p.y,g.M().width()/2-p.x);
            g.d[k].x=p.x;g.d[k].y=p.y;
        }
        g.snapshot();return g;
    }
    static bool agrees(const Obs& real,const Obs& guess) {
        for(int k=0;k<2;k++){
            auto& p=real.p[k]; auto& q=guess.p[k];
            if(p.vis!=q.vis || p.alive!=q.alive) return false;
            if(p.vis && (p.x!=q.x || p.y!=q.y || p.st!=q.st || p.timer!=q.timer))return false;
            const auto& a=real.d[k];const auto& b=guess.d[k];
            if(a.st!=b.st || ((p.vis || a.st!=D_HAND) && (a.x!=b.x || a.y!=b.y)))return false;
        }
        return true;
    }
    static Action openingVariant(Action a,int frame,int trial) {
        if(trial==0 || frame>=2+trial%9) return a;
        const double angle=(trial%2?1.:-1.)*(0.55+0.3*(trial%6));
        const auto x=a.mx,y=a.my;
        a.mx=std::lround(std::cos(angle)*x-std::sin(angle)*y);
        a.my=std::lround(std::sin(angle)*x+std::cos(angle)*y);
        return a;
    }
    void init(const GameInfo& gi) {
        const auto deadline=Clock::now()+std::chrono::milliseconds(640);
        seat=gi.seat;defense.init(gi);
        if(gi.n!=2) return;
        const auto* original=current_info();
        const int enemy=1-seat;
        for(int trial=0;trial<14 && Clock::now()<deadline;trial++){
            Game sim=opening(gi);
            GameInfo ours=gi,other=gi; other.seat=enemy;
            auto player=std::make_unique<ranked_defense::Bot>();
            auto opponent=std::make_unique<published_0::Bot>();
            current_info()=&ours;player->init(ours);
            current_info()=&other;opponent->init(other);
            std::vector<Frame> route;
            while(!sim.over && Clock::now()<deadline){
                Action cmd[2];
                auto obs=sim.observe(seat);
                current_info()=&ours;cmd[seat]=openingVariant(player->decide(obs),int(sim.t),trial);
                player->histA[sim.t%ranked_defense::HISTORY]=cmd[seat];
                route.push_back({obs,cmd[seat]});
                current_info()=&other;cmd[enemy]=opponent->decide(sim.observe(enemy));
                sim.step(cmd);
            }
            current_info()=original;
            if(sim.over && sim.winner==seat){plan=std::move(route);break;}
        }
        current_info()=original;
    }
    Action decide(const Obs& o) {
        Action a=defense.decide(o);
        if(o.t<i64(plan.size())) {
            if(agrees(o,plan[o.t].view)) a=plan[o.t].action;
            else plan.clear();
        }
        defense.histA[o.t%ranked_defense::HISTORY]=a;
        return a;
    }
};
DART_MAIN(Bot)
