struct OpponentFeatures {
    float values[32]{};
    double ux=1,uy=0;
    OpponentFeatures(const dart::Obs& observation,const dart::GameInfo& info) {
        const auto& self=observation.me();
        const auto& enemy=observation.p[1-observation.seat];
        const auto& own_dart=observation.my_dart();
        const auto& enemy_dart=observation.d[1-observation.seat];
        double dx=self.x-enemy.x,dy=self.y-enemy.y;
        double distance=std::hypot(dx,dy);
        if(distance>0){ux=dx/distance;uy=dy/distance;}
        int cursor=0;
        auto scalar=[&](double value){values[cursor++]=float(std::clamp(value,-4.,4.));};
        auto vector=[&](double x,double y,double scale){scalar((x*ux+y*uy)/scale);scalar((-x*uy+y*ux)/scale);};
        scalar(distance/4000.);
        vector(enemy.vx,enemy.vy,info.cfg.run_v);
        vector(self.vx,self.vy,info.cfg.run_v);
        scalar(enemy_dart.st==dart::D_HAND);scalar(own_dart.st==dart::D_HAND);
        for(int state:{int(enemy.st),int(self.st)}) {
            int category=state==dart::S_FREE?0:state==dart::S_THROW||state==dart::S_THROWN?1:state>=dart::S_SLASH&&state<=dart::S_KICKED?2:state==dart::S_DASH?3:4;
            for(int index=0;index<5;++index)scalar(category==index);
        }
        scalar(enemy.cd/30.);scalar(enemy.timer/12.);scalar(self.timer/12.);
        vector(own_dart.x-enemy.x,own_dart.y-enemy.y,4000.);
        vector(own_dart.vx,own_dart.vy,850.);
        vector(enemy_dart.x-self.x,enemy_dart.y-self.y,4000.);
        vector(enemy_dart.vx,enemy_dart.vy,850.);
        for(int direction=0;direction<4;++direction) {
            double x=direction<2?ux:-uy,y=direction<2?uy:ux;
            if(direction%2){x=-x;y=-y;}
            int danger=0;
            for(int radius:{650,1300}) {
                int tile=dart::cell_of_point(info.cfg,info.M(),enemy.x+std::lround(x*radius),enemy.y+std::lround(y*radius),observation.t+8);
                danger=2*danger+(tile==dart::C_PIT||tile==dart::C_WALL);
            }
            scalar(danger/3.);
        }
    }
    void relative(double x,double y,float* out,double minimum=1.)const {
        double length=std::max(minimum,std::hypot(x,y));
        out[0]=float((x*ux+y*uy)/length);
        out[1]=float((-x*uy+y*ux)/length);
    }
};
