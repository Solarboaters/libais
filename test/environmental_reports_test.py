"""Decode complete environmental reports through the public Python binding."""
import json

import ais
import pytest


def uint(value, width):
  return format(value, '0%db' % width)


def report(kind, site, data=None, utc=(25, 14, 37)):
  day, hour, minute = utc
  return (uint(kind, 4) + uint(day, 5) + uint(hour, 5) + uint(minute, 6) +
          uint(site, 7) + (data if data is not None else '0' * 85))


def decode(*reports):
  # ITU message 8 header, DAC 1 / FI 26, followed by 112-bit sensor reports.
  bits = (uint(8, 6) + uint(0, 2) + uint(123456789, 30) + uint(0, 2) +
          uint(1, 10) + uint(26, 6) + ''.join(reports))
  pad = -len(bits) % 6
  bits += '0' * pad
  values = [int(bits[i:i + 6], 2) for i in range(0, len(bits), 6)]
  payload = ''.join(chr(v + 48 + (8 if v >= 40 else 0)) for v in values)
  return ais.decode(payload, pad)


@pytest.mark.parametrize('kind', range(11))
def test_every_sensor_report_has_identity_and_time(kind):
  sensor = decode(report(kind, 42))['reports'][0]
  assert sensor.get('report_type') == kind
  assert sensor.get('site_id') == 42
  assert sensor.get('utc_day') == 25
  assert sensor.get('utc_hr') == 14
  assert sensor.get('utc_min') == 37


def test_multiple_current_reports_retain_their_own_samples():
  # Two independent 2D current profiles must not overwrite one another.
  first = (uint(12, 8) + uint(90, 9) + uint(5, 9)) * 3 + uint(2, 3) + '0000'
  second = (uint(23, 8) + uint(180, 9) + uint(10, 9)) * 3 + uint(3, 3) + '0000'
  decoded = decode(report(4, 1, first), report(4, 2, second))
  profiles = decoded['reports']
  assert len(profiles) == 2
  assert profiles[0].get('currents') is not None
  assert profiles[1].get('currents') is not None
  assert profiles[0]['currents'] == [{'speed': pytest.approx(1.2), 'dir': 90, 'depth': 5}] * 3
  assert profiles[1]['currents'] == [{'speed': pytest.approx(2.3), 'dir': 180, 'depth': 10}] * 3
  assert 'currents' not in decoded


@pytest.mark.parametrize('kind', [5, 6])
def test_two_sample_current_reports_are_complete_and_serializable(kind):
  if kind == 5:
    sample = uint(10, 8) + uint(20, 8) + uint(5, 8) + uint(7, 9)
    data = sample * 2 + uint(1, 3) + '0' * 16
    expected = {'north': 1.0, 'east': 2.0, 'up': 0.5, 'depth': 7}
  else:
    sample = uint(90, 9) + uint(12, 7) + uint(15, 8) + uint(180, 9) + uint(8, 9)
    data = sample * 2 + '0'
    expected = {'bearing': 90, 'dist': 12, 'speed': 1.5, 'dir': 180, 'level': 8}
  decoded = decode(report(kind, 4, data))
  sensor = decoded['reports'][0]
  assert sensor.get('currents') is not None
  assert len(sensor['currents']) == 2
  assert sensor['currents'] == [expected, expected]
  assert json.loads(json.dumps(decoded))['reports'][0]['currents'] == [expected, expected]


@pytest.mark.parametrize('reverse', [False, True], ids=['forward', 'reverse'])
def test_mixed_reports_keep_site_time_and_samples_after_json(reverse):
  # Use distinct samples even within a profile, including two neighbouring
  # sites with the same report type on opposite sides of midnight.
  profile = (uint(10, 8) + uint(45, 9) + uint(3, 9) +
             uint(20, 8) + uint(90, 9) + uint(7, 9) +
             uint(30, 8) + uint(135, 9) + uint(12, 9) + uint(1, 3) + '0000')
  first = uint(10, 8) + uint(20, 8) + uint(30, 8) + uint(7, 9)
  second = uint(40, 8) + uint(50, 8) + uint(60, 8) + uint(12, 9)
  trailer = uint(1, 3) + '0' * 16
  flow = (uint(45, 9) + uint(11, 7) + uint(10, 8) + uint(90, 9) + uint(5, 9) +
          uint(90, 9) + uint(22, 7) + uint(20, 8) + uint(180, 9) + uint(10, 9) + '0')
  samples = [{'north': 1.0, 'east': 2.0, 'up': 3.0, 'depth': 7},
             {'north': 4.0, 'east': 5.0, 'up': 6.0, 'depth': 12}]
  # Report type, site ID, UTC (day, hour, minute), encoded data, expected samples.
  cases = [
      (0, 8, (20, 4, 5), None, None),
      (4, 9, (20, 5, 6), profile, [
          {'speed': 1.0, 'dir': 45, 'depth': 3},
          {'speed': 2.0, 'dir': 90, 'depth': 7},
          {'speed': 3.0, 'dir': 135, 'depth': 12}]),
      (5, 10, (20, 23, 59), first + second + trailer, samples),
      (5, 11, (21, 0, 0), second + first + trailer, samples[::-1]),
      (6, 12, (21, 7, 8), flow, [
          {'bearing': 45, 'dist': 11, 'speed': 1.0, 'dir': 90, 'level': 5},
          {'bearing': 90, 'dist': 22, 'speed': 2.0, 'dir': 180, 'level': 10}]),
  ]
  if reverse:
    cases.reverse()
  decoded = decode(*(report(kind, site, data, utc)
                     for kind, site, utc, data, _ in cases))
  assert 'currents' not in decoded
  restored = json.loads(json.dumps(decoded, allow_nan=False))
  assert restored == decoded
  assert len(restored['reports']) == len(cases)
  for sensor, (kind, site, utc, _, expected) in zip(restored['reports'], cases):
    assert sensor['report_type'] == kind
    assert sensor['site_id'] == site
    assert (sensor['utc_day'], sensor['utc_hr'], sensor['utc_min']) == utc
    if expected is None:
      assert 'currents' not in sensor
    else:
      assert sensor['currents'] == expected
