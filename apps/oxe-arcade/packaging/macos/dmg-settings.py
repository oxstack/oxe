from pathlib import Path

app = Path(defines["app"])
assets = app.parent
files = [str(app), str(assets / ".background")]
symlinks = {"Applications": "/Applications"}
icon = str(assets / "OXEArcade.icns")
background = str(assets / ".background/dmg-background.png")
window_rect = ((160, 160), (680, 420))
icon_locations = {app.name: (164, 218), "Applications": (516, 218)}
icon_size = 96
text_size = 13
format = "UDZO"
filesystem = "HFS+"
shrink = False
