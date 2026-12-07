import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from temper.v3.brain import Brain
from temper.v3.observe import watch
from temper.v3.room import Case, Room, reference_action
from temper.v3.trials import lifetime
from tests.test_v3 import CONFIG, GENOME, tiny_genes


class ObservationTests(unittest.TestCase):
    def test_live_brain_matches_standard_trace(self):
        case = Case(3, "remap", 23)
        profile = {"genes": tiny_genes(), "donor": None}
        expected = lifetime(GENOME, CONFIG, case, profile, record=True)["trace"]
        room = Room(CONFIG["room"], case, None)
        brain = Brain(GENOME, profile["genes"], CONFIG["brain"], case.seed, "intact")
        step = room.step
        def compare(button):
            row = expected[room.tick]
            self.assertEqual(button, row["button"])
            step(button)
            self.assertEqual((room.temp, room.health, room.devices),
                             (row["temperature"], row["health"], row["devices"]))
        def wait(_):
            if room.tick == 96:
                raise KeyboardInterrupt
        with patch.object(room, "step", compare), patch("time.sleep", wait), redirect_stdout(io.StringIO()):
            watch(room, brain, None)
        self.assertEqual(room.tick, len(expected))

    def test_surviving_room_passes_tick_96(self):
        room = Room(CONFIG["room"], Case(3, "remap", 19), None)
        initial = room.mapping.copy()
        for tick in range(1, 121):
            room.step(reference_action(room))
            self.assertEqual(room.mapping, initial if tick < 48 else room.next_mapping)
        self.assertFalse(room.done)

    def test_interrupt_reports_alive(self):
        room = Room(CONFIG["room"], Case(3, "remap", 19), None)
        brain = Brain(GENOME, tiny_genes(), CONFIG["brain"], 19, "intact")
        output = io.StringIO()
        with patch("time.sleep", side_effect=KeyboardInterrupt), redirect_stdout(output):
            watch(room, brain, None)
        self.assertIn("stopped manually, alive | 1 ticks", output.getvalue())
