"""
Download iEEG data from ieeg.org.

Thin wrapper around the ``ieeg`` Python client that pulls a time window of
recording into a pandas DataFrame and returns the sampling frequency. Channels
are fetched in chunks if a single request fails (helps with large channel
counts / server errors).

Requires an ieeg.org account and the ``ieeg`` package:
    pip install ieeg

Originally adapted from work by Andy Revell, Akash Pattnaik and Sarah Lavelle.
"""

import pickle
from numbers import Number

import numpy as np
import pandas as pd


def get_ieeg_data(
    username,
    password_bin_file,
    ieeg_filename,
    start_time_usec,
    stop_time_usec,
    select_electrodes=None,
    ignore_electrodes=None,
    outputfile=None,
    all_channels=False,
):
    """
    Pull a window of iEEG data from ieeg.org.

    Input
        username: your ieeg.org username
        password_bin_file: path to a file containing your ieeg.org password
                           (created with ``Session.method`` / ieeg tooling)
        ieeg_filename: the dataset name on ieeg.org to download from
        start_time_usec: start time within the dataset, in microseconds
        stop_time_usec: stop time within the dataset, in microseconds
            (duration is stop_time_usec - start_time_usec)
        select_electrodes: list of channel names or integer indices to keep
        ignore_electrodes: channel names to exclude
        all_channels: if True, select every available channel
        outputfile: optional path to pickle [DataFrame, fs] to instead of returning

    Output:
        If outputfile is None, returns (df, fs):
            df: pandas DataFrame, samples (rows) x channels (columns)
            fs: float sampling frequency
        Otherwise pickles [df, fs] to outputfile.

    Reading back a pickled file:
        with open(outputfile, 'rb') as f:
            data, fs = pickle.load(f)
    """

    # Imported lazily so the rest of the package works without the ieeg client.
    from ieeg.auth import Session

    attempt = 1

    while True:
        try:
            start_time_usec = int(start_time_usec)
            stop_time_usec = int(stop_time_usec)
            duration = stop_time_usec - start_time_usec
            with open(password_bin_file, "r") as f:
                s = Session(username, f.read())
            ds = s.open_dataset(ieeg_filename)
            all_channel_labels = ds.get_channel_labels()

            if all_channels:
                select_electrodes = all_channel_labels

            assert (select_electrodes is not None) or (ignore_electrodes is not None)

            if select_electrodes is not None:
                if isinstance(select_electrodes[0], Number):
                    channel_ids = select_electrodes
                    channel_names = [all_channel_labels[e] for e in channel_ids]
                elif isinstance(select_electrodes[0], str):
                    channel_ids = [
                        i for i, e in enumerate(all_channel_labels) if e in select_electrodes
                    ]
                    channel_names = select_electrodes
                else:
                    print("Electrodes not given as a list of ints or strings")

            # Split channels into chunks to avoid server errors
            nchs = len(channel_ids)
            chunk_size = max(1, nchs // 4)

            try:
                # Try to get all data at once first
                data = ds.get_data(start_time_usec, duration, channel_ids)
            except Exception:
                # If that fails, get data in chunks
                data = None
                for i in range(0, nchs, chunk_size):
                    chunk_end = min(i + chunk_size, nchs)
                    chunk_ids = channel_ids[i:chunk_end]
                    chunk_data = ds.get_data(start_time_usec, duration, chunk_ids)

                    if data is None:
                        data = chunk_data
                    else:
                        data = np.concatenate((data, chunk_data), axis=1)

            df = pd.DataFrame(data, columns=channel_names)
            fs = ds.get_time_series_details(ds.ch_labels[0]).sample_rate  # get sample rate
            if outputfile:
                with open(outputfile, "wb") as f:
                    pickle.dump([df, fs], f)
            else:
                return df, fs

        except Exception as e:
            if any(str(code) in str(e) for code in ['503', '504', '502', '500']):
                attempt += 1
                print(f'Failed to retrieve ieeg.org data, trying again (attempt {attempt})')
            else:
                print(e)
                raise Exception('Non-server error')
