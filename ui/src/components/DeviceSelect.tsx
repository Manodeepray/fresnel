/**
 * A device dropdown filled from the server's real devices (`GET /system/devices`).
 *
 * Used for every `device` param on the canvas and by the Inspector tab. The list
 * is the *server's* hardware -- on a remote GPU box, its GPUs, not the laptop's.
 * A saved value this machine lacks (a graph written on another box) stays
 * selectable and is marked, rather than silently rewritten.
 */

import { useEffect, useState } from 'react'

import { api } from '@/api/client'
import type { DeviceInfo } from '@/api/types'

export function useDevices(): DeviceInfo[] {
  const [devices, setDevices] = useState<DeviceInfo[]>([{ id: 'cpu', label: 'CPU', kind: 'cpu' }])
  useEffect(() => {
    let live = true
    api
      .devices()
      .then((r) => live && setDevices(r.devices))
      .catch(() => undefined) // offline: CPU only is still a valid answer
    return () => {
      live = false
    }
  }, [])
  return devices
}

function describe(d: DeviceInfo): string {
  if (d.kind !== 'cuda') return `${d.id} · ${d.label}`
  const mem = d.memory_gb != null ? ` · ${d.free_gb ?? '?'}/${d.memory_gb} GB free` : ''
  return `${d.id} · ${d.label}${mem}`
}

interface Props {
  value: string
  onChange: (value: string) => void
  /** Offer `inherit` (trainers, datasets). */
  inherit?: boolean
  style?: React.CSSProperties
}

export function DeviceSelect({ value, onChange, inherit = false, style }: Props) {
  const devices = useDevices()
  const known = new Set(['auto', 'inherit', 'cuda', ...devices.map((d) => d.id)])
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} style={style}>
      {inherit && <option value="inherit">inherit · follow upstream</option>}
      {devices.map((d) => (
        <option key={d.id} value={d.id}>
          {describe(d)}
        </option>
      ))}
      <option value="auto">auto · best available</option>
      {!known.has(value) && <option value={value}>{value} · not on this machine</option>}
    </select>
  )
}
