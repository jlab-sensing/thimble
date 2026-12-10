#! /usr/bin/python3

import pickle as pkl
import matplotlib.pyplot as plt
import glob2

files = glob2.glob("**/*.pkl")

data = []
for file in files:
	with open(file, 'rb') as f:
		tmp = pkl.load(f)
	events = {}
	for event in tmp.events:
		if event.name in events.keys():
			events[f"{event.name}"] += 1
		elif event.name in ["replan", "airbag"]:
			if f"{event.name}_fail" in events.keys() and event.failed:
				events[f"{event.name}_fail"] += 1
			elif f"{event.name}_fail" not in events.keys() and event.failed:
					events[f"{event.name}_fail"] = 1
			elif f"{event.name}_pass" in events.keys() and not event.failed:
				events[f"{event.name}_pass"] += 1
			elif f"{event.name}_pass" not in events.keys() and not event.failed:
				events[f"{event.name}_pass"] = 1
		else:
			events[event.name] = 1
	data.append(events)

for edict in data:
	print(edict.items())
