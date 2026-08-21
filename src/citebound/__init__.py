"""citebound: document question answering that cites its sources.

    from citebound.api.app import create_app
    app = create_app()

Or from the command line::

    citebound serve
    citebound ingest ./handbook.pdf
    citebound ask "what is the refund window?"
"""

__version__ = "0.5.2"

__all__ = ["__version__"]
