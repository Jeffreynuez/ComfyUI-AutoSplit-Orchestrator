"""
AutoSplit Studio - Krita plugin.
Registers the docker: write a character's part list, check what every line
found, then split, fill and bring the parts in as layers, all through ComfyUI.
"""
from krita import Krita, DockWidgetFactory, DockWidgetFactoryBase
from .autosplit_docker import AutoSplitDocker

Krita.instance().addDockWidgetFactory(
    DockWidgetFactory(
        "autosplit_studio",
        DockWidgetFactoryBase.DockRight,
        AutoSplitDocker,
    )
)
