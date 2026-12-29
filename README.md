# homeseek

A simulated home robot that is told to find one particular pair of glasses ("the thin black
rectangular glasses", not the tortoiseshell pair next to them) in a home it has never mapped,
remembers what it saw, and corrects that memory when the glasses have been moved.

This is a simulation project; not deployed on a physical robot. Work in progress, no results yet.

- [Design](docs/spec.md)
- [Decisions](docs/decisions.md)
- [Problems and fixes](docs/problems.md)
- [Credits for the glasses models](docs/credits.md)

Own code is MIT licensed, except `homeseek/third_party/navdp_derived/`, which is adapted from
[NavDP](https://github.com/InternRobotics/NavDP) and stays under CC BY-NC-SA 4.0 (see its
`NOTICE`). Models and scenes keep their own licences and are not redistributed. Renders in
`results/` (the catalogue sheet, the episode example, the detection examples) show HSSD homes
(CC BY-NC 4.0) and credited CC BY 4.0 glasses models and inherit those licences: non-commercial
use only, with the attribution in [docs/credits.md](docs/credits.md).
