"""
Utils module

Contains various utility functions for the operation of the main code.

Variables:
    logger (Logger): Logger variable.

Hidden variables:
    _ansi_re (Pattern): ANSI escape sequence pattern.

Classes:
    ProgressBar: Create a loading bar.
    FramesCounter: Calculate FPS using a time window.

Functions:
    statistics_format: Returns statistics into a structured string.
    esc_latex: Caratheres escape LaTeX.
    num_align: Aligns a number to the left or right with a maximum number of digits.
    round_r: Function to round a number to a specified number of significant 
        digits to the right of the decimal point.
    float_str: Converts a floating-point number displayed in scientific 
        notation to its fixed-point character string representation.
    not_na: Function to apply a specified function to two values if neither is 
        `np.nan`, or return the non-`np.nan` value, or `np.nan` if both are 
        `np.nan`.
    calc_width: Calculate the difference between each data point in 'index'.
    calc_day: Function to calculate the width of the index that each day has.
    text_fix: Function to fix or adjust text.
    get_darguments: Get default arguments.
    get_arguments: Give all arguments given to the function, including defaults.
    gen_datakey: Generate a unique key that represents 'data'.
    nowriteable_dataframe: Makes the elements of a dataframe non-rewritable.
    mult_color: Multiply a color.
    diff_color: Makes a color darker or lighter.
    diff_ccolor: Differentiate a color from another color.
    line2d_collection: Convert a Line2D into a LineCollection.
    get_vertices_ax: Take all the artist of an axis and return the vertices.
    get_vertices: Get the vertices of a matplotlib artist.
    plot_volume: Function to plot volume on a give `Axes`.
    plot_candles: Function to plot candles on a given `Axes`.
    plot_line: Plots a line with data on the provided `Axes`.
    plot_position: Function to plot a trading position.

Hidden Functions:
    _loop_data: Function to extract data from an API with a data per second limit.
"""

from matplotlib.collections import PolyCollection, PatchCollection, LineCollection, Collection
from matplotlib.patches import Rectangle, Patch
from matplotlib.markers import MarkerStyle
from matplotlib import colors as mcolors
from matplotlib.axes._axes import Axes
from matplotlib.artist import Artist
from matplotlib.spines import Spine
from matplotlib.lines import Line2D
import matplotlib as mpl

from collections.abc import Sequence
from time import sleep, perf_counter
from typing import Any, Callable
from hashlib import blake2b
import logging
import shutil
import re

import pandas as pd
import numpy as np

from . import _commons as _cm

logger:logging.Logger = logging.getLogger(__name__)
_ansi_re = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')

class ProgressBar():
    """
    Progress bar

    Create a loading bar.
    Call 'next' method for the next step.

    Attributes:
        size (int|None): Number of steps the loading bar will have.
        noprint (bool): If true, the loading bar is not printed and 
            is returned as a string.
        show_count (bool): Show the step count.

    Private Attributes:
        _step: Last step.
        _rsize: Number of points within the load bar.
        _adder: Dict with additional text to the loading bar.

    Methods:
        pass
    """

    size:int|None
    noprint:bool
    show_count:bool

    _step:int
    _rsize:int
    _adder:dict

    def __init__(self, size:int|None = None, count:bool = True, 
                rsize:int = 46, noprint:bool = False) -> None:
        """
        __init__

        Builder for initializing the class.

        Args:
            size (int|None, optional): Number of steps the loading bar will have.
            count (bool, optional): Show the step count.
            rsize (int, optional): Number of points within the load bar.
            noprint (bool, optional): If true, the loading bar is not printed 
                and is returned as a string.
        """

        if rsize < 1:
            raise ValueError("'rsize' can only be equal to or greater than 1.")

        self.size = size
        self.noprint = noprint
        self.show_count = count

        self._step = 0
        self._adder = {}
        self._rsize = rsize

    def adder_add(self, add:dict) -> None:
        """
        Adder add

        Add additional text to the loading bar.

        Args:
            add (dict): Dictionary where the keys will be the title and 
                the value can be a Callable.
        """

        self._adder.update(add)

    def adder_replace(self, replace:dict) -> None:
        """
        Adder replace

        Replace the dictionary with all the additional text with a new one.

        Args:
            replace (dict): Dictionary where the keys will be the title and 
                the value can be a Callable.
        """

        self._adder = replace

    def adder_clear(self) -> None:
        """
        Adder clear

        Remove all additional text.
        """

        self._adder = {}

    def adder_calc(self) -> str:
        """
        Adder calc

        Based on the '_adder' dictionary, it creates a text 
        that compiles all the additional text with the correct format.

        Returns:
            str: Formated additional text.
        """

        if not len(self._adder):
            return ''

        text = ''
        for k,v in self._adder.items():
            if isinstance(v, Callable):
                v = v()

            text += f'| {str(k).strip()}: {str(v).strip()} '
        return text

    def console_adjust(self, text:str) -> str:
        """
        Console adjust

        Adjust the text to the current console size.

        Args:
            text (str): text.

        Returns:
            str: Adjusted text.
        """

        console_size = shutil.get_terminal_size().columns
        if len(_ansi_re.sub('', text)) > console_size:
            text = text[:console_size-4] + '...'

        return text

    def reset_size(self, size:int) -> None:
        """
        Reset size

        Reset the loading bar.

        Args:
            size (int): New size.
        """

        self.size = size
        self._step = 0

    def next(self) -> str|None:
        """
        Next

        Call this method to advance the loading bar; 
        if size is None or the loading bar is full, nothing is done.

        Returns:
            str|None: Returns the loading bar as a string if 'noprint'.
        """

        if self.size is None or self._step >= self.size:
            return

        self._step += 1
        per = str(int(self._step/self.size*100))
        load = (
            '*'*int(self._rsize*self._step/self.size)
            + ' '*(self._rsize-int(self._rsize*self._step/self.size))
        )

        first = load[:self._rsize//2-int(round(len(per)/2,0))]
        sec = load[self._rsize//2+int(len(per)-round(len(per)/2,0)):]

        text = self.adder_calc()
        progress_bar = (
            f'\r\033[K[{first}{per}%%{sec}] ' 
            + (f' {num_align(self._step, len(str(self.size)))} of {self.size} completed ' 
                if self.show_count else '')
            + (text if text.strip() != '' else '')
        )

        if not self.noprint:
            print(
                self.console_adjust(progress_bar), 
                end='\n' if self._step >= self.size else '', 
                flush=True)

        else: return progress_bar

class FramesCounter():
    """
    Frames Counter

    Calculate FPS using a time window.

    Attributes:
        window (float): Average window duration, in seconds.
        fps (float): Average frames per second.
        ms (float): Average time per frame in milliseconds.

    Private Attributes:
        _flist: List of times for each frame; the number of items 
            is determined by the time window.
        _total: Sum of the elements of 'flist', added separately.
        _last: Time of last frame.

    Methods:
        reset(): Reset the registred frames.
        set_last(): Set the last frame time to the current time.
        frame(): Save a frame.

    Example:
        Measure fps::

            counter = FramesCounter(window=0.5)
            for _ in range(100):
                counter.frame()
                ...
                print(f"{counter.fps:.0f} fps")
    """

    window:float

    _flist:list[float]
    _total:float
    _last:float

    def __init__(self, window:float = 0.5) -> None:
        """
        __init__

        Builder for initializing the class.

        Args:
            window (float): Average window duration, in seconds.
        """

        self.window = window

        self._flist = []
        self._total = 0.
        self._last = perf_counter()

    def reset(self) -> None:
        """
        Reset

        Reset the registred frames.
        """
        self._flist = []
        self._total = 0.

    def set_last(self) -> None:
        """
        Set last

        Set the last frame time to the current time.
        Marks the start of the section to measure.

        Example:
            Measure only a function::

                counter = FramesCounter(window=0.5)
                for _ in range(100):
                    counter.set_last()
                    my_function_to_measure()
                    counter.frame()
   
                    print(f"{counter.fps:.0f} fps")
        """
        self._last = perf_counter()

    def frame(self):
        """
        Frame

        Save a frame.
        """

        now = perf_counter()
        calc = now-self._last
    
        self._flist.append(calc)
        self._total += calc
        self._last = now

        while len(self._flist) > 1 and self._total > self.window: 
            self._total -= self._flist[0]
            del self._flist[0]

    @property
    def ms(self) -> float:
        """
        Milliseconds

        Return:
            float: Average time per frame in milliseconds.
        """
        return self._total / len(self._flist) * 1000 if self._flist else 0.0

    @property
    def fps(self) -> float:
        """
        Frames per second

        Return:
            float: Average frames per second.
        """
        if self._flist and self._total > 0:
            return len(self._flist)/self._total
        return 0.

def statistics_format(data:dict, title:str | None = None, 
                      val_tt:Sequence|None = None) -> str:
    """
    Statistics format.

    This function takes a dictionary of metrics and values, optionally with 
    colors, and formats them into a structured string for console output.

    Args:
        data (dict): A dictionary containing metrics and values. Format: 
            {
            "metric":"value",
            "another_metric": ["value", backpy._commons.__COLORS['COLOR']]
            }
            If a metric value is a list, the second element should be a color.
        title (str | None, optional): Statistics title.
        val_tt (list|None, optional): Name of the metrics and values.
            Default: ('Metric', 'Value').

    Returns:
        str: A formatted string representation of the statistics.
    """
    if not bool(title): title = ''
    if val_tt is None: val_tt = ('Metric', 'Value')

    values = []
    for i in data:
        values.append([i+':'])
        if isinstance(data[i], list) and len(data[i]) > 1:
            values[-1].extend([
                data[i][1]+str(data[i][0])+_cm.COLORS['RESET'], str(data[i][0])
                ])
        else:
            values[-1].append(
                str(data[i][0]) if isinstance(data[i], list) else str(data[i]))

    min_len = max(
        len(max(values, key=lambda x: len(x[0]))[0]) + 
            len(max(values, key=lambda x: len(x[-1]))[-1]) + 1 - len(title), 
        len(' '.join(val_tt))-len(title),
        4
    )

    text = f"""
    {val_tt[0]+' '*(min_len+len(title)-len(''.join(val_tt)))+val_tt[1]}
    {(_cm.COLORS['BOLD'] + 
      '-'*(min_len//2) + 
      title + '-'*(min_len//2) + 
      ('-' if min_len//2 != min_len/2 else '') + _cm.COLORS['RESET'])}
    """
    text +='\n'.join(values[i][0] + 
                     ' '*(min_len+len(title)-len(values[i][0]+values[i][-1])) + 
                     values[i][1] for i in range(len(values)))
    text = text_fix(text, False)

    return text

def esc_latex(text:str) -> str:
    """
    Escape LaTeX

    Caratheres escape LaTeX.

    Args:
        text (str): Text to escape.

    Returns:
        str: Resulting text.
    """
    replacements = {
        '_': r'\_',
        '^': r'\^{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '\\': r'\textbackslash{}',
    }

    return ''.join(replacements.get(c, c) for c in text)

def num_align(num:float|np.floating, digits:int = 4, side:bool = True) -> str:
    """
    Align a number.

    Aligns a number to the left or right with a maximum number of digits.

    Args:
        num (float|floating): The number to align.
        digits (int, optional): Total number of digits in the result.
        side (bool, optional): Align to the left (False) or right (True).

    Returns:
        str: The aligned number as a string.
    """
    num_ = str(num)
    int_part = str(int(num))

    side_c = lambda x: str(x).rjust(digits) if side else str(x).ljust(digits)

    if len(num_) == digits:
        return num_
    elif len(num_) < digits:
        return side_c(num_)
    elif len(int_part) == digits-1:
        return side_c(int_part)
    elif len(int_part) >= digits:
        simbol = '+' + '-' * (int_part[0] == '-')
        return simbol+int_part[-digits+len(simbol):] 

    data_s = side_c(round(num, digits-len(int_part)-1))
    return data_s if _cm.user_config.dots else data_s.replace('.', ',')

def round_r(num:float|np.floating|int, r:int = 1, alw_dec:bool = False) -> float|int:
    """
    Round right.

    Rounds `num` to have at most `r` significant digits to the right of the 
    decimal point. If `num` is `np.nan` or evaluates to `None`, it returns 0.
    It does not accept scientific notation.

    Args:
        num (float|floating|int): The number to round.
        r (int, optional): Maximum number of significant digits to the right of 
            the decimal point. Defaults to 1.
        alw_dec (bool, optional): Always decimals, it makes there 'r' minimum decimals, 
            no matter how many integers there are.

    Returns:
        float|int: The rounded number or 0 if `num` is `np.nan` or evaluates to 
            `None`.
    """

    if num is None or np.isnan(num) or np.isinf(num):
        return 0
    elif int(num) == num:
        return int(num)

    outd = str(num).split('.')[0].replace('-', '')
    len_outd = len(outd) if alw_dec and outd != '0' else 0

    return (float(round(num, r)) if alw_dec else round(num)
        if len(outd) >= r 
        else float(f'{{:.{r+len_outd}g}}'.format(num)))

def float_str(num:float|int) -> str:
    """
    Float to str

    Converts a floating-point number displayed in scientific 
    notation to its fixed-point character string representation, 
    preserving all significant digits.

    Args:
        num (float|int): Number to convert.

    Returns:
        str: Fixed-point character string representation.
    """
    if 'e' not in repr(num):
        return repr(num)

    mantissa, exp = repr(num).split('e')
    return f"{num:.{-int(exp)+len(mantissa.replace('.', '').replace('-', ''))-1}f}"

def not_na(x:Any, y:Any, f:Callable = max) -> Any:
    """
    If not np.nan.

    Applies function `f` to `x` and `y` if neither of them are `np.nan`. If one 
    of them is `np.nan`, returns the value that is not `np.nan`. If both are 
    `np.nan`, `np.nan` is returned.

    Args:
        x (Any): The first value.
        y (Any): The second value.
        f (Callable, optional): Function to apply to `x` and `y` if neither is 
            `np.nan`. Defaults to `max`.

    Returns:
        Any: The result of applying `f` to `x` and `y`, or the non-`np.nan` value, 
            or `np.nan` if both are `np.nan`.
    """

    return y if np.isnan(x) else x if np.isnan(y) else f(x, y)

def calc_width(index:pd.Index|np.ndarray) -> float:
    """
    Calc width.
    
    Calculate the difference between each data point in 'index'.

    Args:
        index (Index|ndarray): The index of the data.

    Returns:
        float: The width of `index`.
    """

    return 1. if len(index) <= 1 else np.median(np.diff(index))

def calc_day(interval:str = '1d', width:float = 1) -> float:
    """
    Calc day width.

    Function to calculate the width of the index that each day has.

    Args:
        interval (str, optional): The width interval.
        width (float, optional): The width of each candle.

    Returns:
        float: The width of the day.
    """

    match ''.join(filter(str.isalpha, interval)):
        case 'm' | 'min':
            unit_large = 1440
        case 'h':
            unit_large = 24
        case 'd' | 'day':
            unit_large = 1
        case 's' | 'wk' | 'w':
            unit_large = 1/7
        case 'mo' | 'M':
            unit_large = 1/(365/12)
        case _:
            unit_large = 1

    digit_str = ''.join(filter(str.isdigit, interval))
    return unit_large/(int(digit_str) if digit_str else 1)*width

def text_fix(text:str, newline_exclude:bool = True) -> str:
    """
    Text fix.

    Processes the `text` to remove common leading spaces and to remove line breaks or not. 

    Args:
        text (str): Text to process.
        newline_exclude (bool, optional): If True, excludes line breaks. Default is True.

    Returns:
        str: `text` without the common leading spaces on each line.
    """

    return ''.join(line.lstrip() + ('\n' if not newline_exclude else '')  
                        for line in text.split('\n'))

def get_darguments(func: Callable) -> dict:
    """
    Get default arguments

    It takes the default arguments in a function.

    Args:
        func (Callable): Function.

    Returns:
        dict: Return dict with arg:default.
    """

    df = func.__defaults__ or () 
    code = func.__code__

    name_df = code.co_varnames[code.co_argcount-len(df):code.co_argcount]

    def_arguments = dict(zip(name_df, df))
    return def_arguments

def get_arguments(func:Callable, *args, **kwargs) -> dict:
    """
    Get arguments

    Give all arguments given to the function, including defaults.

    Args:
        func (Callable): Function.
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        dict: Return dict with arg:value.
    """

    code = func.__code__
    name_df = code.co_varnames[:code.co_argcount]

    arguments = get_darguments(func)
    arguments.update(zip(name_df[:len(args)], args))
    arguments.update(kwargs)

    return arguments

def gen_datakey(data:pd.Series|pd.DataFrame|np.ndarray, size:int = 8) -> str:
    """
    Generate  data key

    Generate a unique key that represents 'data'.
    The key depends solely on the bytes of the value.

    Args:
        data (pd.Series|pd.DataFrame|np.ndarray): The input data.
        size (int, optional): Digest size in bytes. Key is 2*'size' chars.

    Returns:
        str: The generated key.
    """

    if isinstance(data, (pd.Series, pd.DataFrame)):
        raw = data.to_numpy()
    elif isinstance(data, np.ndarray):
        raw = data

    if raw.dtype == object:
        logger.warning(
            "'data' has an 'object' dtype. Keying it is much slower")
        raw = pd.util.hash_array(raw.ravel())

    return blake2b(raw.tobytes(), digest_size=size).hexdigest()

def nowriteable_dataframe(df:pd.DataFrame) -> None:
    """
    No writeable dataframe

    Makes the elements of a dataframe non-rewritable, 
    although block could be replaced.

    Args:
        df (DataFrame): DataFrame.
    """

    for block in df._mgr.blocks:
        values = block.values
        if isinstance(values, np.ndarray):
            values.flags.writeable = False
        elif hasattr(values, '_ndarray'):
            values._ndarray.flags.writeable = False

def mult_color(color:str, multiplier:float = 1) -> tuple[float, ...]:
    """
    Multiply a color

    Args:
        color (str): String allowed by Matplotlib as color.
        multiplier (float): multiplier.

    Returns:
        tuple[float, ...]: Rgb color.
    """

    rgb = mpl.colors.to_rgb(color)
    return tuple(min(1., max(c*multiplier, 0)) for c in rgb)

def diff_color(color:str, factor:float = 1, 
               line:float = 0.2) -> tuple[float, ...]:
    """
    Different color

    Makes a color darker or lighter.
    Based on 'factor' the color will be modified to be different than 'color'.

    Args:
        color (str): String allowed by Matplotlib as color.
        factor (float, optional): Darkening/Lightening Factor. 
            Each RGB color with a value between 0 and 1 will 
            be multiplied by this factor.
        line (float, optional): Lightening barrier from 1 to 0 for the color 
            if when darkening it darkens less than the 'line' 
            number the opposite will be done (lightening).

    Returns:
        tuple[float, ...]: Rgb color.
    """

    if line > 1 or line < 0:
        raise ValueError("'line' can only be between 0 and 1 or equal.")
    elif factor > 1 or factor < 0:
        raise ValueError("'factor' can only be between 0 and 1 or equal.")

    rgb = mpl.colors.to_rgb(color) 

    return tuple((dk := c * (1 - factor),
                min(1., c * (1 + factor)) if dk <= line else dk)[1]
                for c in rgb)

def diff_ccolor(color:str, dcolor:str, factor:float = 1, 
               line:float = 0.2) -> tuple[float, ...]:
    """
    Different color to color

    Makes a color darker or lighter.
    Based on 'factor' the color will be modified to be different than 'dcolor'.

    Args:
        color (str): String allowed by Matplotlib as color.
        dcolor (str): Color to differentiate. String allowed by Matplotlib as color.
        factor (float, optional): Darkening/Lightening Factor. 
            Each RGB color with a value between 0 and 1 will 
            be multiplied by this factor.
        line (float, optional): Line of action, if 'color' is within the 
            range of 'dcolor'*(1+line), 'dcolor'*(1-line) the color is 
            modified, otherwise it is not modified.

    Returns:
        tuple[float, ...]: Rgb color.
    """

    if line > 1 or line < 0:
        raise ValueError("'line' can only be between 0 and 1 or equal.")
    elif factor > 1 or factor < 0:
        raise ValueError("'factor' can only be between 0 and 1 or equal.")

    rgb = mpl.colors.to_rgb(color) 
    rgb_d = mpl.colors.to_rgb(dcolor) 

    return tuple(rgb[i] if v >= rgb_d[i]*(1+line) or v <= rgb_d[i]*(1-line) 
                 else min(1., v*(1+factor)) for i,v in enumerate(rgb))

def line2d_collection(line:Line2D, ax:Axes|None = None, 
                    remove:bool = True) -> LineCollection|None:
    """
    Line2D to LineCollection

    Convert a Line2D into a LineCollection.

    Note:
        The line markers are lost.

    Args:
        line (Line2D): Line to convert.
        ax (Axes|None, optional): Axes, leave it on None if you do not want the line added.
        remove (bool, optional): Remove Line2D.

    Return:
        LineCollection|None: Returns None if the Line2d only has 1 point.
    """

    x = np.asarray(line.get_xdata())
    y = np.asarray(line.get_ydata())

    if len(x) <= 1:
        return

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = LineCollection(
        segments, # pyrefly: ignore
        colors=line.get_color(),
        linewidths=line.get_linewidth(),
        linestyles=line.get_linestyle(),
        zorder=line.get_zorder(),
        label=line.get_label(),
        alpha=line.get_alpha(),
    )

    if remove: line.remove()
    if ax: ax.add_collection(lc) # pyrefly: ignore

    return lc

def get_vertices_ax(ax:Axes, ex_bkg:bool = True) -> np.ndarray|None:
    """
    Get vertices from axes

    Take all the children of the axis and return the vertices as an ndarray.

    Args:
        ax (Axes): Axes.
        ex_bkg (bool): Exclude children with the attribute '_is_background'.
    """

    all_verts = []
    for art in ax.get_children():
        if getattr(art, '_is_background', False) and ex_bkg:
            continue

        verts = get_vertices(art)
        if verts is not None and len(verts):
            all_verts.append(verts)

    if not all_verts:
        return None

    return np.concatenate(all_verts)

def get_vertices(artist:Artist, sup_nan:bool = True) -> np.ndarray|None:
    """
    Get vertices

    Get the vertices of a matplotlib artist.

    Args:
        artist (Artist): The matplotlib artist.
        sup_nan (bool, optional): Whether to suppress NaN values. Defaults to True.

    Returns:
        ndarray|None: The vertices of the artist, or None if the artist is not supported.
    """

    if isinstance(artist, Line2D):
        vr = artist.get_xydata()
    elif isinstance(artist, Collection):
        paths = artist.get_paths()
        if not paths: return
        vr = np.concatenate([p.vertices for p in paths])
    elif isinstance(artist, Patch) and not isinstance(artist, Spine):
        vr = artist.get_path().transformed(artist.get_patch_transform()).vertices
    else:
        return

    result = np.asarray(vr)
    if sup_nan:
        result = result[~np.isnan(result).any(axis=1)]

    return result

def plot_volume(ax:Axes, data:pd.Series, 
                width:float = 1, color:str = 'tab:orange', 
                alpha:float = 1, zorder:float = 1, 
                lim:bool = True) -> None:
    """
    Volume draw

    Plots volume on the provided `ax`.

    Args:
        ax (Axes): The `Axes` object where the volume will be drawn.
        data (Series): Data to draw the volume.
        width (float, optional): Width of each bar.
        color (str, optional): Color of the volume.
        alpha (float, optional): Opacity of the volume.
        zorder (float, optional): Z-order of the volume.
        lim (bool, optional): Configure the axis limits.
    """

    idx = data.index.to_numpy()
    n = len(data)

    x0, x1 = idx - width/2, idx + width/2
    y0, y1 = np.zeros(n), data.to_numpy()

    verts = np.empty((n, 4, 2))
    verts[:, 0] = np.column_stack([x0, y0])
    verts[:, 1] = np.column_stack([x1, y0])
    verts[:, 2] = np.column_stack([x1, y1])
    verts[:, 3] = np.column_stack([x0, y1])

    ax.add_collection(PolyCollection(verts, color=color, # type: ignore
        linewidth=0, alpha=alpha, zorder=zorder,), autolim=False)

    if lim:
        ax.set_ylim(top=data.max()*1.1 or 1)
        ax.set_xlim(data.index.values[0]-(width*len(data.index)/10), 
                    data.index.values[-1]+(width*len(data.index)/10))

def plot_candles(ax:Axes, data:pd.DataFrame, 
                 width:float = 1, color_up:str = 'g', 
                 color_down:str = 'r', color_n:str = 'k',
                 alpha:float = 1, zorder:float = 1, 
                 lim:bool = True) -> None:
    """
    Candles draw

    Plots candles on the provided `ax`.

    Args:
        ax (Axes): The `Axes` object where the candles will be drawn.
        data (DataFrame): Data to draw the candles. 
            Need 'close', 'open', 'high', 'low' columns.
        width (float, optional): Width of each candle.
        color_up (str, optional): Color of the candle when the price rises. 
        color_down (str, optional): Color of the candle when the price falls. 
        color_n (str, optional): Color of the candle when the price does not move. 
        alpha (float, optional): Opacity of the candles.
        zorder (float, optional): Z-order of the candles.
        lim (bool, optional): Configure the axis limits.
    """

    idx = data.index.to_numpy()
    o = data['open'].to_numpy()
    c = data['close'].to_numpy()
    h = data['high'].to_numpy()
    l = data['low'].to_numpy()
    n = len(data)

    colors = np.array([
        mcolors.to_rgba(color_n, alpha), # type: ignore
        mcolors.to_rgba(color_up, alpha), # type: ignore
        mcolors.to_rgba(color_down, alpha), # type: ignore
    ])
    slc = np.select([c == o, c >= o], [0, 1], default=2)

    # Drawing vertical lines.
    wick_verts:np.ndarray = np.empty((n, 2, 2))
    wick_verts[:, 0, 0] = idx
    wick_verts[:, 0, 1] = l
    wick_verts[:, 1, 0] = idx
    wick_verts[:, 1, 1] = h

    ax.add_collection(LineCollection(wick_verts, zorder=zorder, # type: ignore
        colors=colors[slc], alpha=alpha, linewidths=1,), autolim=False)

    # Bar drawing.
    x0, x1 = idx - width / 2, idx + width / 2
    y0, y1 = np.minimum(o, c), np.maximum(o, c)

    body_verts = np.empty((n, 4, 2))
    body_verts[:, 0] = np.column_stack([x0, y0])
    body_verts[:, 1] = np.column_stack([x1, y0])
    body_verts[:, 2] = np.column_stack([x1, y1])
    body_verts[:, 3] = np.column_stack([x0, y1])

    ax.add_collection(PolyCollection(body_verts, color=colors[slc],  # type: ignore
        linewidth=0, alpha=alpha, zorder=zorder,), autolim=False)

    # Manual lim
    if lim:
        ylim_range = h.max()-l.min()
        ax.set_ylim(l.min()-ylim_range*0.1, h.max()+ylim_range*0.1)
        ax.set_xlim(data.index.values[0]-(width*len(data.index)/10), 
                    data.index.values[-1]+(width*len(data.index)/10))

def plot_line(ax:Axes, data:pd.Series, 
            width:float = 1, color_up:str = 'g', 
            color_down:str = 'r', color_n:str = 'k',
            alpha:float = 1, zorder:float = 1, 
            lim:bool = False) -> None:
    """
    Line draw.

    Plots a line with data on the provided `ax`.

    Args:
        ax (Axes): The `Axes` object where the line will be drawn.
        data (Series): Data to draw the line.
        width (float, optional): Used to calculate the margin on the sides.
            Width of each point.
        color_up (str, optional): Color of the line when the price rises. 
        color_down (str, optional): Color of the line when the price falls. 
        color_n (str, optional): Color of the line when the price does not move. 
        alpha (float, optional): Opacity of the line.
        zorder (float, optional): Z-order of the line, the zorder varies between the 
            value and +0.02 for the different line colors.
        lim (bool, optional): Configure the axis limits.
    """

    x = data.index.to_numpy()
    y = data.to_numpy()

    groups:dict[str, dict] = {
        'n': {'xy':([],[]), 'color':color_n},
        'u': {'xy':([],[]), 'color':color_up},
        'd': {'xy':([],[]), 'color':color_down},
    }

    for a, b, c, d in zip(x[:-1], y[:-1], x[1:], y[1:]):   
        key = 'n' if b == d else 'u' if b < d else 'd'

        groups[key]['xy'][0].extend([a, c, np.nan])
        groups[key]['xy'][1].extend([b, d, np.nan])

    ax.plot(groups['n']['xy'][0], groups['n']['xy'][1], color=groups['n']['color'], 
        zorder=zorder, alpha=alpha, scalex=False, scaley=False)

    u_z = p_z = zorder+0.01
    if y.sum() > 0:
        u_z = u_z + 0.01
    else:
        p_z = p_z + 0.01

    ax.plot(groups['u']['xy'][0], groups['u']['xy'][1], color=groups['u']['color'], 
        zorder=u_z, alpha=alpha, scalex=False, scaley=False)
    ax.plot(groups['d']['xy'][0], groups['d']['xy'][1], color=groups['d']['color'], 
        zorder=p_z, alpha=alpha, scalex=False, scaley=False)

    if lim:
        ax.set_ylim(data.min()*0.98, data.max()*1.02)
        ax.set_xlim(data.index.values[0]-(width*len(data.index)/10), 
                    data.index.values[-1]+(width*len(data.index)/10))

def plot_position(trades:pd.DataFrame, ax:Axes, color_take:str = 'green', 
                  color_stop:str = 'red', alpha:float = 1, 
                  alpha_arrow:float = 1, arrow_fact:float = 0.2, 
                  operation_route:bool | None = True, closing_markets:bool = True,
                  route_zorder:float = 0.9, markers_zorder:float = 1.1
                  ) -> list[PatchCollection|Collection]:
    """
    Position Draw.

    Plots positions on your `ax`.

    Note:
        The arrow and 'x' markers indicate where the position was closed.
        The 'V' and '^' markers indicate the direction of the position.

    Args:
        trades (DataFrame): Trades data to draw. Columns: see _commons.__get_trades.
        ax (Axes): Axes where it is drawn.
        color_take (str, optional): Color for positive positions.
        color_stop (str, optional): Color for negative positions.
        alpha (float, optional): Opacity of the elements.
        alpha_arrow (float, optional): Opacity of arrow, type marker, and close marker.
        arrow_fact (float, optional): Indicates how much the colors of the arrows darken or lighten.
            If you don't want this to happen, leave it at 0.
        operation_route (bool | None, optional): If True, traces the route of the operation.
            None, it doesn't draw the color but it does draw the arrow.
        closing_markets (bool, optional): If True, draws markers for closing positions.
        route_zorder (float, optional): Z-order of the operation route. It varies between the value and -0.1.
        markers_zorder (float, optional): Z-order of the markers.
    
    Returns:
        list[PatchCollection|Collection]: List of the collections added to the `ax`.
    """

    # Corrections
    if 'positionDate' not in trades.columns:
        trades['positionDate'] = np.nan
    if 'positionClose' not in trades.columns:
        trades['positionClose'] = np.nan
    if 'profitPer' not in trades.columns:
        trades['profitPer'] = np.nan
    collections:list[PatchCollection|Collection] = []

    # Draw routes of the operations.
    if operation_route or operation_route is None:

        segments:list = [[(d, o), (pd, c)] for d, o, pd, c in zip(
            trades['date'], 
            trades['positionOpen'],
            trades['positionDate'],
            trades['positionClose'],)]

        collections.append(ax.add_collection(LineCollection( # type: ignore
            segments,
            colors="grey",
            linestyles=(0, (5, 5)),
            linewidths=0.8,
            alpha=alpha_arrow,
            zorder=route_zorder # type: ignore
        )))

    color_close:list = trades.apply(
        lambda x: (
            color_take if ((x['typeSide'] and x['positionClose'] >= x['positionOpen']) or 
                (not x['typeSide'] and x['positionClose'] <= x['positionOpen'])) else color_stop
        ), axis=1).to_list()

    if operation_route:
        routes = [
            Rectangle(
                (xi, yi), (pdi - xi), hi)
            for xi, yi, hi, pdi in zip(
                trades['date'],
                trades['positionOpen'],
                trades['positionClose'] - trades['positionOpen'],
                trades['positionDate']
        )]

        collections.append(ax.add_collection(PatchCollection(routes, color=color_close, # type: ignore
                                        alpha=alpha, linewidth=0, zorder=route_zorder-0.1)))

    # Drawing of the closing marker of the operations.
    if ('positionDate' in trades.columns and 
        'positionClose' in trades.columns and closing_markets):

        collections.append(
            ax.scatter(trades['positionDate'].to_numpy(), trades['positionClose'].to_numpy(), 
                  c=color_close, s=30, marker=MarkerStyle('x'), 
                  alpha=alpha_arrow, zorder=markers_zorder))

    up_type:Callable = lambda x: x['positionOpen'] if x['typeSide'] == 1 else None
    down_type:Callable = lambda x: x['positionOpen'] if x['typeSide'] != 1 else None

    # Drawing of the position type marker.
    collections.append(
        ax.scatter(trades['date'].to_numpy(), 
                trades.apply(up_type, axis=1), 
                color=diff_color(color_take, factor=arrow_fact, line=0.2), s=30, 
                marker=MarkerStyle('^'), alpha=alpha_arrow, zorder=markers_zorder))

    collections.append(
        ax.scatter(trades['date'].to_numpy(), 
               trades.apply(down_type, axis=1),
               color=diff_color(color_stop, factor=arrow_fact, line=0.2), s=30, 
               marker=MarkerStyle('v'), alpha=alpha_arrow, zorder=markers_zorder))

    return collections

def _loop_data(function:Callable, bpoint:Callable, initf:Callable, init:int, timeout:float) -> pd.DataFrame:
    """
    Data loop.

    Runs a loop to extract data from an API with a data per second limit.

    Args:
        function (Callable): A callable function that retrieves data from an API or another source. 
            The function must accept an integer (`init`) as its argument and 
            return data in a format that can be converted to a pandas DataFrame.
        bpoint (Callable): A callable function used as a breaking point checker. 
            It should accept the result of 'function'. 
            If it returns True, the loop stops without saving the results.
        initf (Callable): Function that updates the value of 'init', 
            must accept the last result as a dataframe.
        init (int): The initial value to pass to the `function`. Commonly represents a starting 
            timestamp or other incremental parameter needed to retrieve paginated data.
        timeout (float): The time in seconds to wait between consecutive function calls, allowing 
            adherence to API rate limits.

    Returns:
        DataFrame: DataFrame with all extracted data.
    """
    data = pd.DataFrame()

    while True:
        result = function(init)
        if bpoint(result):
            break

        n_data = pd.DataFrame(result)
        data = pd.concat([data, n_data], ignore_index=True)

        init = initf(n_data)
        sleep(timeout)
    return data
