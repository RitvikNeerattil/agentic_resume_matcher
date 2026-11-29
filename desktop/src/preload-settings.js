'use strict';
// Preload for the settings window only. The main (Next.js) window has none.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('shortlistSettings', {
  get: () => ipcRenderer.invoke('settings:get'),
  test: (input) => ipcRenderer.invoke('settings:test', input),
  save: (input) => ipcRenderer.invoke('settings:save', input),
  close: () => ipcRenderer.invoke('settings:close'),
});
