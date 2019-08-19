# -*- coding: utf-8 -*-
"""
Created on Wed Jan 16 13:37:39 2019

@author: bmenetoff
"""

from __future__ import print_function

from time import sleep



string = "The words in this sentence should appear letter by letter."



print("Please wait if you don't see another sentence appearing below.", end="\n\n")



for characters in string:

    # If flush disabled the another line will appear at once and not char by char.

    print(characters, end="")

    sleep(.1)