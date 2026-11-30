using LiveMaps=std::array<std::shared_ptr<const Map>,PH>;
struct SafetyRollout {
    static bool equal(Action left,Action right) {
        return left.act==right.act && left.mx==right.mx && left.my==right.my &&
               left.ax==right.ax && left.ay==right.ay;
    }
    static Action continuation(const Game& game,int player,Action opening,int tick) {
        if (tick==0) return opening;
        Action command;
        command.mx=opening.mx; command.my=opening.my;
        if (opening.act==A_DASH && game.dash_moving(game.p[player])) {
            V offset{game.p[1-player].x-game.p[player].x,game.p[1-player].y-game.p[player].y};
            if (dot(offset,offset)<=game.cf.slash_reach*game.cf.slash_reach) {
                command.act=A_MELEE; command.ax=offset.x; command.ay=offset.y;
            }
        }
        return command;
    }
    static int losses(const Game& initial,int player,Action candidate,
                      const std::array<Action,3>& responses,const LiveMaps& terrain) {
        int count=0,horizon=candidate.act==A_DASH?8:4;
        for (const Action response:responses) {
            Game trial=initial;
            trial.record=false;
            for (int tick=0; tick<horizon&&!trial.over; ++tick) {
                int stage=std::min(phase(trial.t),trial.M().nwave);
                if (trial.live_fallen!=stage) {
                    trial.live=terrain[stage]; trial.live_fallen=stage;
                }
                Action commands[2];
                commands[player]=continuation(trial,player,candidate,tick);
                commands[1-player]=continuation(trial,1-player,response,tick);
                trial.step(commands);
            }
            count+=!trial.p[player].alive;
        }
        return count;
    }
};
