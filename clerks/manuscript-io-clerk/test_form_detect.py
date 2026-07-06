#!/usr/bin/env python3
"""Hermetic tests for deterministic FORM detection (form_detect.py).

Pins the MECHANISM (a stage play -> "drama"; prose -> "novel" via the conservative
double-gate), not the provisional thresholds. The debate loop scored a play with
prose metrics because the pipeline had no FORM signal; this is the fix's floor."""
import unittest

from form_detect import detect_form

# A stage play: dense speaker cues + act/scene headers + stage directions.
DRAMA = """ACT I. SCENE I.
A chocolate-house.
[Enter MIRABELL and FAINALL, rising from cards.]
MIRABELL.  You are a fortunate man, Mr. Fainall.
FAINALL.  Have we done?
MIRABELL.  What you please. I'll play on to entertain you.
FAINALL.  No, I'll give you your revenge another time.
MIRABELL.  You are a pleasant fellow.
FAINALL.  The coldness of a losing gamester lessens the pleasure.
MIRABELL.  I'd no more play with a man that slighted his ill fortune.
FAINALL.  You have a taste extremely delicate.
MIRABELL.  Not at all. I am thinking that I am so unhappy.
FAINALL.  Confess you have been kinder to the lady.
MIRABELL.  Faith, we are not exactly such friends.
FAINALL.  [Aside.] He has a mind to be gone.
MIRABELL.  Where are the rest of the company?
FAINALL.  They are at the masquerade tonight.
[Exit FAINALL.]
MIRABELL.  I'll be there before them.
SCENE II.
WITWOUD.  Afford me your compassion, my dears.
"""

# Plain narrative prose — no cues, no structure.
PROSE = """The Klondike trail wound north through the silent pines.
Buck had never seen such cold, and he did not understand it.
Snow fell without end, burying the camp and the dogs alike.
He pulled at the traces until his shoulders ached and burned.
The men spoke little, and when they did their words were short.
Night came early and stayed long over the frozen river.
Somewhere a wolf called, and Buck lifted his head to listen.
The fire guttered low against the wind off the mountains.
Hunger was a constant companion on that endless white road.
Day after day the sled groaned forward over the drifts.
The driver cursed and the whip cracked above the team.
Buck learned the law of club and fang the hard way.
He remembered the sun-warmed valley he had lost forever.
But memory was a luxury the trail did not permit for long.
The pack moved as one body through the gathering dark.
Ice formed on his muzzle and weighed upon his coat.
Still he pulled, because to stop was to be left behind.
The far-off howl came again, nearer now and insistent.
Something old stirred in him, older than the camps of men.
He did not yet have a name for it, but he would.
"""

# Prose with dialogue + honorific-led lines (some match the cue regex) BUT no
# act/scene/stage-direction scaffolding -> the double-gate must keep it "novel".
PROSE_DIALOGUE = """Mrs. Bennet was a woman of mean understanding and little information.
Mr. Bennet replied only that she was quite mistaken in the matter.
Mrs. Long had told her of the new tenant at Netherfield Park.
Mr. Bingley, it was said, had four or five thousand a year.
"You take delight in vexing me," she said with great feeling.
He had no compassion whatever for her poor nerves that evening.
The girls gathered by the window to watch the carriage pass.
Elizabeth said nothing, but she observed a great deal.
Jane hoped only that everyone might be agreeable and kind.
The evening wore on in the usual round of small complaints.
Mrs. Bennet returned again and again to the single subject.
Mr. Bennet retreated, as was his custom, into dry silence.
Dinner was announced and the family went in to table.
The candles burned low before the conversation finally ended.
Nothing was settled, as nothing ever was in that house.
And so the long familiar evening drew to its close.
"""


class TestDetectForm(unittest.TestCase):
    def test_stage_play_is_drama(self):
        self.assertEqual(detect_form(DRAMA), "drama")

    def test_plain_prose_is_novel(self):
        self.assertEqual(detect_form(PROSE), "novel")

    def test_prose_with_honorifics_and_dialogue_stays_novel(self):
        # cue-like lines exist, but with NO act/scene/stage structure the
        # double-gate must NOT promote prose to drama
        self.assertEqual(detect_form(PROSE_DIALOGUE), "novel")

    def test_empty_is_novel(self):
        self.assertEqual(detect_form(""), "novel")
        self.assertEqual(detect_form("   \n  \n"), "novel")

    def test_too_short_is_novel(self):
        # below the min-lines floor we don't try to call a play
        self.assertEqual(detect_form("MIRABELL.  A line.\nFAINALL.  Another."), "novel")


if __name__ == "__main__":
    unittest.main()
