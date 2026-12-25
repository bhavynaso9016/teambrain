---
title: Lessons learned - camera harness connector pull-out
date: 2026-09-30
tags: [lessons-learned, electrical, PN-10055, PN-10060, CR-2026-037]
author: Wiring systems
---
In the endurance test, the 12-pin connector PN-10060 came loose from the camera wiring harness PN-10055 in 2 of 40 samples. Root cause: the harness had no strain relief at the exit, so vibration pulled directly on the connector.

Fix: a strain relief clip was added at the harness exit (CR-2026-037, approved). No connector change was needed.

Lesson: for every harness with a connector near a vibrating part, check strain relief in the design review, not only in the endurance test.
