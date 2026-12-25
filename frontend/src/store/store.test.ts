import { describe, expect, it } from 'vitest';
import { store, setTheme, toggleSidebar, clearSession } from './index';

describe('FinGuard UI & Auth Store', () => {
  it('toggles theme and sidebar state cleanly', () => {
    store.dispatch(setTheme('light'));
    expect(store.getState().ui.theme).toBe('light');
    store.dispatch(setTheme('dark'));
    expect(store.getState().ui.theme).toBe('dark');

    const before = store.getState().ui.sidebarCollapsed;
    store.dispatch(toggleSidebar());
    expect(store.getState().ui.sidebarCollapsed).toBe(!before);
  });

  it('clears auth session cleanly', () => {
    store.dispatch(clearSession());
    expect(store.getState().auth.accessToken).toBeNull();
    expect(store.getState().auth.user).toBeNull();
  });
});
