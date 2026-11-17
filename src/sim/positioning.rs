//! Analysis hook (`HorseInput::track_positioning`): whether a horse is ahead of every other horse of its running style
//! as it enters each phase, which the team trial positioning score reads. The test is on the distances before the
//! step, as the game judges a phase change.

use crate::sim::race::Race;

/// Phase entries kept: MiddleRun to Finished.
pub const TRACKED_PHASES: i32 = 4;

/// At the start of a step: whether each tracked horse is ahead of the other horses of its running style.
pub fn before_step(race: &mut Race) {
    for i in 0..race.horses.len() {
        if !race.input.horses[i].track_positioning || race.horses[i].positioning_entered >= TRACKED_PHASES {
            continue;
        }
        let (style, distance) = (race.horses[i].horse_data.running_style, race.horses[i].distance);
        let others = race.horses.iter().enumerate().filter(|&(j, h)| j != i && h.horse_data.running_style == style);
        race.horses[i].positioning_ahead = others.into_iter().all(|(_, h)| h.distance < distance);
    }
}

/// At the end of a step: the phases each tracked horse entered in it.
pub fn after_step(race: &mut Race) {
    for i in 0..race.horses.len() {
        if !race.input.horses[i].track_positioning {
            continue;
        }
        let h = &mut race.horses[i];
        while h.positioning_entered < TRACKED_PHASES && h.phase as i32 > h.positioning_entered {
            if h.positioning_ahead {
                h.positioning_bits |= 1 << h.positioning_entered;
            }
            h.positioning_entered += 1;
        }
    }
}
