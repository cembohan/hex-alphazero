use crate::board::Side;
use crate::position::Position;

/// A game from its first action on. Players are 0 (acts first) and 1. They are not colours: a swap
/// exchanges the colours, while every action, swap included, passes the turn to the other player.
#[derive(Clone, Debug)]
pub struct Game {
    position: Position,
    history: Vec<u8>,
    over: bool,
}

impl Game {
    pub fn new(size: u8, swap_rule: bool) -> Self {
        Game { position: Position::new(size, swap_rule), history: Vec::new(), over: false }
    }

    /// Start from any position that nobody has won yet. Player 0 is the one to move in it.
    pub fn from_position(position: Position) -> Result<Self, String> {
        if [Side::Red, Side::Blue].iter().any(|&side| position.board.connected(side)) {
            return Err("the game is already over in that position".into());
        }
        Ok(Game { position, history: Vec::new(), over: false })
    }

    pub fn position(&self) -> &Position {
        &self.position
    }

    /// Every action so far. Its length is the number of turns played.
    pub fn history(&self) -> &[u8] {
        &self.history
    }

    /// The player whose turn it is. Once the game is over, that is the loser.
    pub fn to_act(&self) -> u8 {
        (self.history.len() % 2) as u8
    }

    /// The player who has won, or `None` while the game goes on. Only a side that has just placed a stone
    /// can have connected, so it is always the player who acted last.
    pub fn winner(&self) -> Option<u8> {
        self.over.then_some(1 - self.to_act())
    }

    /// Legal actions, rising. Empty once the game is over.
    pub fn actions(&self) -> Vec<u8> {
        if self.over {
            Vec::new()
        } else {
            self.position.actions().collect()
        }
    }

    pub fn play(&mut self, action: u8) -> Result<(), String> {
        if self.over {
            return Err("the game is over".into());
        }
        if !self.position.is_legal(action) {
            return Err(format!("illegal action {action}"));
        }
        self.over = self.position.apply(action);
        self.history.push(action);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(size: u8, swap: bool, actions: &[u8]) -> Game {
        let mut g = Game::new(size, swap);
        for (i, &a) in actions.iter().enumerate() {
            assert_eq!((g.winner(), g.to_act() as usize), (None, i % 2));
            g.play(a).unwrap();
        }
        g
    }

    /// Checked by hand on 3 x 3. Cells: 0 1 2 / 3 4 5 / 6 7 8, and 9 is swap.
    #[test]
    fn the_winner_is_a_player_not_a_colour() {
        // No swap: player 0 is Red and fills the middle column 1, 4, 7.
        assert_eq!(play(3, true, &[1, 0, 4, 3, 7]).winner(), Some(0));
        // No swap: player 1 is Blue and fills the middle row 3, 4, 5.
        assert_eq!(play(3, true, &[0, 3, 1, 4, 8, 5]).winner(), Some(1));
        // Swap: player 1 takes over the Red stone on 1 and finishes 1, 4, 7. Red wins again, for player 1.
        let g = play(3, true, &[1, 9, 0, 4, 3, 7]);
        assert_eq!(g.winner(), Some(1));
        assert!(g.position().board.connected(Side::Red));
        // Swap: player 0 is now Blue, moves next, and fills 3, 4, 5.
        let g = play(3, true, &[0, 9, 3, 1, 4, 8, 5]);
        assert_eq!(g.winner(), Some(0));
        assert!(g.position().board.connected(Side::Blue));
    }

    #[test]
    fn a_finished_game_takes_no_more_actions() {
        let mut g = play(3, false, &[1, 0, 4, 3, 7]);
        assert!(g.actions().is_empty() && g.play(2).is_err());
        assert_eq!(g.history(), [1, 0, 4, 3, 7]);
        assert!(Game::from_position(*g.position()).is_err());
    }

    #[test]
    fn illegal_actions_change_nothing() {
        let mut g = play(3, true, &[4]);
        for a in [4, 10, 255] {
            assert!(g.play(a).is_err());
        }
        assert_eq!((g.history(), g.to_act()), (&[4u8][..], 1));
    }

    #[test]
    fn starts_from_given_stones() {
        // Blue to move with 3, 4 in place: player 0 is Blue here and wins at once with 5.
        let p = Position::from_stones(3, 1, 1 << 3 | 1 << 4, Side::Blue).unwrap();
        let mut g = Game::from_position(p).unwrap();
        g.play(5).unwrap();
        assert_eq!(g.winner(), Some(0));
        assert!(Position::from_stones(3, 1, 1, Side::Red).is_err());
        assert!(Position::from_stones(3, 1 << 9, 0, Side::Red).is_err());
    }
}
